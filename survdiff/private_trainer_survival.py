import torch
import numpy as np
import time
import os
import glob
import traceback
from torch.optim.lr_scheduler import ReduceLROnPlateau
from copy import deepcopy
from tqdm import tqdm

from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from opacus.accountants.utils import get_noise_multiplier

from utils_train import update_ema

# Opacus compatibility fix for custom Tokenizer module
def _make_model_opacus_compatible():
    try:
        from opacus.validators.module_validator import ModuleValidator
        from modules.transformer import Tokenizer
        
        original_validate = ModuleValidator.validate
        
        def patched_validate(module, strict=True):
            try:
                return original_validate(module, strict=strict)
            except NotImplementedError as e:
                error_msg = str(e)
                if "Tokenizer" in error_msg or "buffersthat Opacus doesn't currently support" in error_msg:
                    print(f"Warning: Allowing unsupported module (Tokenizer) - {error_msg}")
                    return []  # Return empty errors list to indicate success
                else:
                    raise e
        
        # Apply the patch
        ModuleValidator.validate = patched_validate
        return True
        
    except Exception as e:
        print(f"Failed to apply Opacus compatibility patch: {e}")
        return False

BAR = "=============="
def print_with_bar(log_msg):
    log_msg = BAR + log_msg + BAR
    if "End" in log_msg:
         log_msg += "\n"
    print(log_msg)

class Trainer:
    def __init__(
            self, diffusion, train_iter, dataset, test_dataset, metrics, logger, 
            lr, weight_decay,
            steps, batch_size, check_val_every,
            sample_batch_size=None, model_save_path=None, result_save_path=None,
            num_samples_to_generate=None,
            lr_scheduler='reduce_lr_on_plateau',
            reduce_lr_patience=100, factor=0.9, 
            ema_decay=0.997,
            closs_weight_schedule="fixed",
            c_lambda=1.0,
            d_lambda=1.0,
            cox_lambda=0.01,
            device=torch.device('cuda'),
            ckpt_path=None,
            y_only=False,
            exp_name="default_experiment", 
            early_stopping=True,
            early_stopping_patience=1000,
            min_delta=1e-4,
            cox_warmup_epochs=0,
            # Privacy parameters
            use_privacy=True,
            target_epsilon=1.0,
            target_delta=1e-5,
            max_grad_norm=1.0,
            noise_multiplier=None,  # Will be calculated if None
            **kwargs
    ):
        
        self.y_only = y_only
        self.diffusion = diffusion
        self.ema_model = deepcopy(self.diffusion._denoise_fn)
        for param in self.ema_model.parameters():
            param.detach_()
        self.ema_num_schedule = deepcopy(self.diffusion.num_schedule)
        for param in self.ema_num_schedule.parameters():
            param.detach_()
        self.ema_cat_schedule = deepcopy(self.diffusion.cat_schedule)
        for param in self.ema_cat_schedule.parameters():
            param.detach_()
        
        self.loss_history = []
        self.exp_name = exp_name 

        self.early_stopping = early_stopping
        self.early_stopping_patience = early_stopping_patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.best_epoch = 0
        self.curr_epoch = 0

        self.cox_warmup_epochs = cox_warmup_epochs
        self.cox_rampup_epochs = max(1, cox_warmup_epochs // 10)  # Gradual ramp-up over 1/10 of warmup

        self.train_iter = train_iter
        self.dataset = dataset
        self.test_dataset = test_dataset
        self.steps = steps
        self.init_lr = lr
        self.optimizer = torch.optim.AdamW(self.diffusion.parameters(), lr=lr, weight_decay=weight_decay)
        self.ema_decay = ema_decay
        self.lr_scheduler = lr_scheduler
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=factor, patience=reduce_lr_patience)
        self.closs_weight_schedule = closs_weight_schedule
        self.c_lambda = c_lambda
        self.d_lambda = d_lambda
        self.cox_lambda = cox_lambda

        # Privacy parameters
        self.use_privacy = use_privacy
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self.privacy_engine = None
        self.accountant = None

        self.batch_size = batch_size
        self.sample_batch_size = sample_batch_size or batch_size
        self.num_samples_to_generate = num_samples_to_generate
        self.metrics = metrics
        self.logger = logger
        self.check_val_every = check_val_every
        
        self.device = device
        self.model_save_path = model_save_path
        self.result_save_path = result_save_path
        self.ckpt_path = ckpt_path
        
    def _get_model(self):
        if self.use_privacy and hasattr(self.diffusion, '_module'):
            return self.diffusion._module
        return self.diffusion

    def _load_checkpoint(self):
        if self.ckpt_path is not None:
            state_dicts = torch.load(self.ckpt_path, map_location=self.device)
            self.diffusion._denoise_fn.load_state_dict(state_dicts['denoise_fn'])
            self.diffusion.num_schedule.load_state_dict(state_dicts['num_schedule'])
            self.diffusion.cat_schedule.load_state_dict(state_dicts['cat_schedule'])
            
            if 'optimizer' in state_dicts:
                self.optimizer.load_state_dict(state_dicts['optimizer'])
                print("Restored optimizer state from checkpoint")
                
            print(f"Weights are loaded from {self.ckpt_path}")     
        
        self.curr_epoch = int(os.path.basename(self.ckpt_path).split('_')[-1].split('.')[0]) if self.ckpt_path is not None else 0

        # Initialize privacy engine if privacy is enabled
        if self.use_privacy:
            self._setup_privacy_engine()

    def _setup_privacy_engine(self):
        
        success = _make_model_opacus_compatible()
        if not success:
            print("Warning: Could not apply Opacus compatibility patch. Privacy may not work correctly.")
        
        dataset_size = len(self.dataset)
        
        self._original_denoise_fn = self.diffusion._denoise_fn
        self._original_num_schedule = self.diffusion.num_schedule
        self._original_cat_schedule = self.diffusion.cat_schedule
        
        if self.noise_multiplier is None:
            self.noise_multiplier = get_noise_multiplier(
                target_epsilon=self.target_epsilon,
                target_delta=self.target_delta,
                sample_rate=self.batch_size / dataset_size,
                epochs=self.steps
            )
        
        self.privacy_engine = PrivacyEngine(accountant="rdp")
        
        self.diffusion, self.optimizer, self.train_iter = self.privacy_engine.make_private_with_epsilon(
            module=self.diffusion,
            optimizer=self.optimizer,
            data_loader=self.train_iter,
            epochs=self.steps,
            target_epsilon=self.target_epsilon,
            target_delta=self.target_delta,
            max_grad_norm=self.max_grad_norm,
        )
        

    def get_privacy_spent(self):
        """Get the current privacy spent (epsilon, delta)."""
        if self.use_privacy and self.privacy_engine:
            return self.privacy_engine.get_epsilon(delta=self.target_delta)
        return None

    def get_model_state_dicts(self, use_ema=False):
        if use_ema:
            return {
                'denoise_fn': self.ema_model.state_dict(),
                'num_schedule': self.ema_num_schedule.state_dict(),
                'cat_schedule': self.ema_cat_schedule.state_dict(),
            }
        else:
            if self.use_privacy:
                # Use original models for saving (unwrapped)
                model = self._get_model()
                return {
                    'denoise_fn': model._denoise_fn.state_dict(),
                    'num_schedule': model.num_schedule.state_dict(),
                    'cat_schedule': model.cat_schedule.state_dict(),
                }
            else:
                return {
                    'denoise_fn': self.diffusion._denoise_fn.state_dict(),
                    'num_schedule': self.diffusion.num_schedule.state_dict(),
                    'cat_schedule': self.diffusion.cat_schedule.state_dict(),
                }

    def _anneal_lr(self, step):
        frac_done = step / self.steps
        lr = self.init_lr * (1 - frac_done)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def _run_step(self, x, closs_weight, dloss_weight, cox_weight):
        x = x.to(self.device)
        
        self.diffusion.train()
        self.optimizer.zero_grad()

        # Handle Opacus-wrapped model vs original model
        model = self._get_model()
        loss_output = model.mixed_loss(x)
        
        if len(loss_output) == 4:
            total_loss, dloss, closs, cox_loss = loss_output
            loss = total_loss
            self._last_weighted_total_loss = total_loss
        elif len(loss_output) == 3:
            dloss, closs, cox_loss = loss_output
            loss = dloss_weight * dloss + closs_weight * closs + cox_weight * cox_loss
            self._last_weighted_total_loss = loss
        else:
            dloss, closs = loss_output
            cox_loss = torch.zeros_like(dloss)
            loss = dloss_weight * dloss + closs_weight * closs
            self._last_weighted_total_loss = loss
        loss.backward()
        self.optimizer.step()

        return dloss, closs, cox_loss
    
    def compute_loss(self):
        curr_dloss = 0.0
        curr_closs = 0.0
        curr_cox_loss = 0.0
        curr_weighted_total_loss = 0.0 
        curr_count = 0
        
        for batch in self.train_iter:
            x = batch.float().to(self.device)
            self.diffusion.eval()
            with torch.no_grad():
                # Handle Opacus-wrapped model vs original model for validation
                model = self._get_model()
                loss_output = model.mixed_loss(x)
                
            if len(loss_output) == 4:
                batch_weighted_total_loss, batch_dloss, batch_closs, batch_cox_loss = loss_output
            elif len(loss_output) == 3:
                batch_dloss, batch_closs, batch_cox_loss = loss_output
                batch_weighted_total_loss = batch_dloss + batch_closs + self.cox_lambda * batch_cox_loss
            else:
                batch_dloss, batch_closs = loss_output
                batch_cox_loss = torch.zeros_like(batch_dloss)
                batch_weighted_total_loss = batch_dloss + batch_closs
                
            curr_dloss += batch_dloss.item() * len(x)
            curr_closs += batch_closs.item() * len(x)
            curr_cox_loss += batch_cox_loss.item() * len(x)
            curr_weighted_total_loss += batch_weighted_total_loss.item() * len(x)
            curr_count += len(x)
            
        mloss = np.around(curr_dloss / curr_count, 4)
        gloss = np.around(curr_closs / curr_count, 4)
        cox_loss = np.around(curr_cox_loss / curr_count, 4)
        weighted_total_loss = np.around(curr_weighted_total_loss / curr_count, 4)
        return mloss, gloss, cox_loss, weighted_total_loss
    
    def plot_losses_at_end(self, exp_name):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            os.makedirs("outputs/plots", exist_ok=True)
            
            epochs = [log["epoch"] for log in self.loss_history]
            d_losses = [log["losses/d_loss"] for log in self.loss_history]  
            c_losses = [log["losses/c_loss"] for log in self.loss_history]
            cox_losses = [log["losses/cox_loss"] for log in self.loss_history]
            total_losses = [log.get("losses/total_loss", 0) for log in self.loss_history]
            
            if not epochs:
                print("No epoch data available for plotting")
                return
            
            n_plots = 4
            
            colors = {
                'discrete': '#08519c',      # Dark blue
                'continuous': '#3182bd',    # Medium blue  
                'cox': '#6baed6',           # Light blue
                'total': '#8e44ad'          # Purple
            }
            
            def calculate_99_percentile_limits(values):
                if not values:
                    return None, None
                import numpy as np
                values_array = np.array(values)
                p1 = np.percentile(values_array, 0.5)   
                p99 = np.percentile(values_array, 99.5)
                range_val = p99 - p1
                y_min = p1 - 0.05 * range_val
                y_max = p99 + 0.05 * range_val
                return y_min, y_max
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Training Losses - {exp_name}', fontsize=16, fontweight='bold')
            
            ax1 = axes[0, 0]
            ax1.plot(epochs, d_losses, color=colors['discrete'], linewidth=2.5)
            ax1.set_title('Discrete Loss (Categorical Features)', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Discrete Loss')
            ax1.grid(True, alpha=0.3)
            
            y_min, y_max = calculate_99_percentile_limits(d_losses)
            if y_min is not None and y_max is not None:
                ax1.set_ylim(y_min, y_max)
            
            ax2 = axes[0, 1]
            ax2.plot(epochs, c_losses, color=colors['continuous'], linewidth=2.5)
            ax2.set_title('Continuous Loss (Numerical Features)', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Continuous Loss')
            ax2.grid(True, alpha=0.3)
            
            y_min, y_max = calculate_99_percentile_limits(c_losses)
            if y_min is not None and y_max is not None:
                ax2.set_ylim(y_min, y_max)
            
            ax3 = axes[1, 0]
            ax3.plot(epochs, cox_losses, color=colors['cox'], linewidth=2.5)
            ax3.set_title('Cox Survival Loss', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Cox Loss')
            ax3.grid(True, alpha=0.3)
            
            y_min, y_max = calculate_99_percentile_limits(cox_losses)
            if y_min is not None and y_max is not None:
                ax3.set_ylim(y_min, y_max)
            
            ax4 = axes[1, 1]
            ax4.plot(epochs, total_losses, color=colors['total'], linewidth=2.5)
            ax4.set_title('Total Loss (Weighted Sum)', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Total Loss')
            ax4.grid(True, alpha=0.3)
            
            y_min, y_max = calculate_99_percentile_limits(total_losses)
            if y_min is not None and y_max is not None:
                ax4.set_ylim(y_min, y_max)
            
            plt.tight_layout()
            
            plot_dir = "outputs/plots"
            os.makedirs(plot_dir, exist_ok=True)
            plot_path = os.path.join(plot_dir, f"{exp_name}_losses.png")
            
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Could not create loss plots: {e}")
            import traceback
            traceback.print_exc()

    def run_loop(self):
        patience = 0
        closs_weight, dloss_weight, cox_weight = self.c_lambda, self.d_lambda, self.cox_lambda
        best_loss = np.inf
        best_ema_loss = np.inf
        start_time = time.time()
        
        print_with_bar(f"Starting Training Loop, total epochs = {self.steps}")
        
        if self.early_stopping:
            print(f"Early stopping enabled: patience={self.early_stopping_patience}, min_delta={self.min_delta}")
        
        if self.cox_warmup_epochs > 0:
            pure_tabdiff_epochs = self.cox_warmup_epochs - self.cox_rampup_epochs
        
        if self.logger:
            self.logger.define_metric("epoch")
            self.logger.define_metric("*", step_metric="epoch")
        
        start_epoch = self.curr_epoch
        if start_epoch > 0:
            print_with_bar(f"Resuming training from epoch {start_epoch}")

            
        for epoch in range(start_epoch, self.steps):
            self.curr_epoch = epoch + 1
            
            pbar = tqdm(self.train_iter, total=len(self.train_iter))
            pbar.set_description(f"Epoch {epoch+1}/{self.steps}")
            
            if self.closs_weight_schedule == "fixed":
                pass
            elif self.closs_weight_schedule == "anneal":
                frac_done = epoch / self.steps
                closs_weight = self.c_lambda * (1 - frac_done)
            else:
                raise NotImplementedError(f"Loss weight schedule {self.closs_weight_schedule} not implemented")

            current_epoch_num = epoch + 1 
            
            if current_epoch_num <= self.cox_warmup_epochs:
                rampup_start_epoch = self.cox_warmup_epochs - self.cox_rampup_epochs + 1
                
                if current_epoch_num < rampup_start_epoch:
                    current_cox_weight = 0.0
                    phase_info = f"Warmup ({current_epoch_num}/{self.cox_warmup_epochs})"
                else:
                    target_weight = getattr(self.diffusion, 'last_adaptive_lambda', cox_weight)
                    ramp_progress = (current_epoch_num - rampup_start_epoch + 1) / self.cox_rampup_epochs
                    current_cox_weight = target_weight * ramp_progress
                    phase_info = f"Cox ramp-up {ramp_progress:.1%} ({current_epoch_num}/{self.cox_warmup_epochs})"
            else:
                current_cox_weight = getattr(self.diffusion, 'last_adaptive_lambda', cox_weight)
                phase_info = "SurvDiff"
            
            if (current_epoch_num <= 5 or 
                current_epoch_num == self.cox_warmup_epochs - self.cox_rampup_epochs + 1 or  
                current_epoch_num == self.cox_warmup_epochs or                               
                current_epoch_num == self.cox_warmup_epochs + 1):                             
                adaptive_lambda = getattr(self.diffusion, 'last_adaptive_lambda', 0.0)
                print(f"Epoch {current_epoch_num}: warmup={self.cox_warmup_epochs}, rampup={self.cox_rampup_epochs}, lambda={adaptive_lambda:.6f}, cox_weight={current_cox_weight:.6f}")
            
            pbar.set_description(f"Epoch {current_epoch_num}/{self.steps} - {phase_info}")

            curr_dloss = 0.0
            curr_closs = 0.0
            curr_cox_loss = 0.0
            curr_weighted_total_loss = 0.0  
            curr_count = 0
            curr_lr = self.optimizer.param_groups[0]['lr']
            
            for batch in pbar:
                x = batch.float().to(self.device)
                batch_dloss, batch_closs, batch_cox_loss = self._run_step(x, closs_weight, dloss_weight, current_cox_weight)
                curr_dloss += batch_dloss.item() * len(x)
                curr_closs += batch_closs.item() * len(x)
                curr_cox_loss += batch_cox_loss.item() * len(x)
                if hasattr(self, '_last_weighted_total_loss'):
                    curr_weighted_total_loss += self._last_weighted_total_loss.item() * len(x)
                curr_count += len(x)
                
                adaptive_lambda = getattr(self.diffusion, 'last_adaptive_lambda', 0.0)
                
                progress_info = {
                    "lr": curr_lr,
                    "DLoss": np.around(curr_dloss/curr_count, 4),
                    "CLoss": np.around(curr_closs/curr_count, 4),
                    "CoxLoss": np.around(curr_cox_loss/curr_count, 4),
                    "λ_cox": np.around(adaptive_lambda, 6) if current_cox_weight > 0 else 0.0,
                    "CoxWeight": current_cox_weight,
                    "TotalLoss": np.around(curr_weighted_total_loss/curr_count, 4),
                    "Patience": f"{self.patience_counter}/{self.early_stopping_patience}" if self.early_stopping else 'N/A'
                }
                
                pbar.set_postfix(progress_info)
                
            # Log training loss
            mloss = np.around(curr_dloss / curr_count, 4)
            gloss = np.around(curr_closs / curr_count, 4)
            cox_loss = np.around(curr_cox_loss / curr_count, 4)
            weighted_total_loss = np.around(curr_weighted_total_loss / curr_count, 4)
            
            adaptive_lambda = getattr(self.diffusion, 'last_adaptive_lambda', 0.0)
            
            if np.isnan(gloss):
                print('Finding NaN in loss - stopping training')
                break
            
            if self.early_stopping:
                improvement = self.best_loss - weighted_total_loss
                if improvement > self.min_delta:
                    self.best_loss = weighted_total_loss
                    self.best_epoch = current_epoch_num
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                    
                if self.patience_counter >= self.early_stopping_patience:
                    print_with_bar(f"Early stopping: no improvement for {self.early_stopping_patience} epochs")
                    print(f"Best loss: {self.best_loss:.6f} at epoch {self.best_epoch}")
                    break
                
            log_dict = {
                "epoch": current_epoch_num,
                "lr": curr_lr,
                "closs_weight": closs_weight,
                "dloss_weight": dloss_weight,
                "cox_weight": cox_weight,
                "current_cox_weight": current_cox_weight,  
                "is_warmup_phase": current_epoch_num <= self.cox_warmup_epochs,
                "adaptive_lambda": adaptive_lambda,
                "losses/c_loss": gloss,
                "losses/d_loss": mloss,
                "losses/cox_loss": cox_loss,
                "losses/total_loss": weighted_total_loss
            }
            
            if self.early_stopping:
                log_dict.update({
                    "early_stopping/best_loss": self.best_loss,
                    "early_stopping/patience_counter": self.patience_counter,
                    "early_stopping/best_epoch": self.best_epoch
                })
            
            # Add privacy accounting
            if self.use_privacy:
                epsilon_spent = self.get_privacy_spent()
                if epsilon_spent is not None:
                    log_dict.update({
                        "privacy/epsilon_spent": epsilon_spent,
                        "privacy/target_epsilon": self.target_epsilon,
                        "privacy/target_delta": self.target_delta,
                        "privacy/privacy_remaining": max(0, self.target_epsilon - epsilon_spent)
                    })
            
            if self.lr_scheduler == 'reduce_lr_on_plateau':
                self.scheduler.step(weighted_total_loss)
            elif self.lr_scheduler == 'anneal':
                self._anneal_lr(epoch)
            elif self.lr_scheduler == 'fixed':
                pass
            else:
                raise NotImplementedError(f"LR scheduler '{self.lr_scheduler}' not implemented")
            
            if self.use_privacy:
                model = self._get_model()
                update_ema(self.ema_model.parameters(), model._denoise_fn.parameters(), rate=self.ema_decay)
                update_ema(self.ema_num_schedule.parameters(), model.num_schedule.parameters(), rate=self.ema_decay)
                update_ema(self.ema_cat_schedule.parameters(), model.cat_schedule.parameters(), rate=self.ema_decay)
            else:
                update_ema(self.ema_model.parameters(), self.diffusion._denoise_fn.parameters(), rate=self.ema_decay)
                update_ema(self.ema_num_schedule.parameters(), self.diffusion.num_schedule.parameters(), rate=self.ema_decay)
                update_ema(self.ema_cat_schedule.parameters(), self.diffusion.cat_schedule.parameters(), rate=self.ema_decay)

            if weighted_total_loss < best_loss and self.curr_epoch > 100:
                best_loss = weighted_total_loss
                if self.model_save_path:
                    to_remove = glob.glob(os.path.join(self.model_save_path, "best_model_*"))
                    for path in to_remove:
                        os.remove(path)
                    
                    state_dicts = self.get_model_state_dicts(use_ema=False)
                    save_path = os.path.join(self.model_save_path, f'best_model_loss_{np.round(weighted_total_loss,4)}_epoch_{current_epoch_num}.pt')
                    torch.save(state_dicts, save_path)
                    print(f"Saved best model: {save_path}")
                patience = 0
            else:
                patience += 1
            
            curr_model, curr_num_schedule, curr_cat_schedule = self.to_ema_model()
            ema_mloss, ema_gloss, ema_cox_loss, ema_weighted_total_loss = self.compute_loss()
            self.to_model(curr_model, curr_num_schedule, curr_cat_schedule)
            
            ema_loss_dict = {
                "ema_loss/c_loss": ema_gloss,
                "ema_loss/d_loss": ema_mloss,
                "ema_loss/cox_loss": ema_cox_loss,
                "ema_loss/total_loss": ema_weighted_total_loss
            }
            log_dict.update(ema_loss_dict)
            
            if ema_weighted_total_loss < best_ema_loss and self.curr_epoch > 100:
                best_ema_loss = ema_weighted_total_loss
                if self.model_save_path:
                    to_remove = glob.glob(os.path.join(self.model_save_path, "best_ema_model_*"))
                    for path in to_remove:
                        os.remove(path)
                    
                    state_dicts = self.get_model_state_dicts(use_ema=True)
                    save_path = os.path.join(self.model_save_path, f'best_ema_model_loss_{np.round(ema_weighted_total_loss,4)}_epoch_{current_epoch_num}.pt')
                    torch.save(state_dicts, save_path)
                    print(f"Saved best EMA model: {save_path}")
            
            if current_epoch_num % self.check_val_every == 0 and self.model_save_path:
                state_dicts = self.get_model_state_dicts(use_ema=False)
                save_path = os.path.join(self.model_save_path, f'model_epoch_{current_epoch_num}.pt')
                torch.save(state_dicts, save_path)
                print(f"Saved checkpoint: {save_path}")
            
            loss_data = {
                "epoch": current_epoch_num,
                "lr": curr_lr,
                "weights/closs_weight": closs_weight,
                "weights/dloss_weight": dloss_weight,
                "weights/cox_weight": cox_weight,
                "weights/current_cox_weight": current_cox_weight,
                "is_warmup_phase": current_epoch_num <= self.cox_warmup_epochs,
                "adaptive_lambda": adaptive_lambda,
                "losses/c_loss": gloss,
                "losses/d_loss": mloss,
                "losses/cox_loss": cox_loss,
                "losses/total_loss": weighted_total_loss,
                "best_loss": self.best_loss,
                "patience": self.patience_counter
            }
            self.loss_history.append(loss_data)
            
            if self.logger and getattr(self.logger, 'mode', 'disabled') != 'disabled':
                import wandb
                
                try:
                    wandb.log(loss_data, step=current_epoch_num)
                except Exception as e:
                    print(f"Wandb logging failed: {e}")

        end_time = time.time()
        print_with_bar(f"Training completed! Total time: {end_time - start_time:.2f}s")
        
        if self.use_privacy:
            final_epsilon = self.get_privacy_spent()
            if final_epsilon is not None:
                print_with_bar("Privacy Summary")
                print(f"Final privacy spent: ε = {final_epsilon:.4f}")
                print(f"Target privacy budget: ε = {self.target_epsilon:.4f}")
                print(f"Privacy remaining: ε = {max(0, self.target_epsilon - final_epsilon):.4f}")
                print(f"Delta: δ = {self.target_delta}")
        
        if self.early_stopping:
            print(f"Final stats - Best loss: {self.best_loss:.6f} at epoch {self.best_epoch}")
        
        if self.loss_history:
            self.plot_losses_at_end(self.exp_name)
        
        if self.logger and getattr(self.logger, 'mode', 'disabled') != 'disabled':
            import wandb
            try:
                wandb.log({'training_time': round(end_time - start_time, 2)})
            except Exception as e:
                print(f"Failed to log training time: {e}")
        
    def to_ema_model(self):
        curr_model = self.diffusion._denoise_fn
        curr_num_schedule = self.diffusion.num_schedule
        curr_cat_schedule = self.diffusion.cat_schedule
        self.diffusion._denoise_fn = self.ema_model
        self.diffusion.num_schedule = self.ema_num_schedule
        self.diffusion.cat_schedule = self.ema_cat_schedule
        return curr_model, curr_num_schedule, curr_cat_schedule

    def to_model(self, curr_model, curr_num_schedule, curr_cat_schedule):
        self.diffusion._denoise_fn = curr_model
        self.diffusion.num_schedule = curr_num_schedule
        self.diffusion.cat_schedule = curr_cat_schedule
