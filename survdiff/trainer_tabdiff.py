"""
modified from https://github.com/MinkaiXu/TabDiff/tree/main

"""
import torch
import time
import os
from torch.optim.lr_scheduler import ReduceLROnPlateau
from copy import deepcopy
from tqdm import tqdm

from utils_train import update_ema

BAR = "=============="
def print_with_bar(log_msg):
    log_msg = BAR + log_msg + BAR
    if "End" in log_msg:
         log_msg += "\n"
    print(log_msg)

class TabDiffTrainer:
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
            device=torch.device('cuda'),
            ckpt_path=None,
            exp_name="default_experiment", 
            early_stopping=True,
            early_stopping_patience=1000,
            min_delta=1e-4,
            **kwargs
    ):
        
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
        self.train_iter = train_iter
        self.dataset = dataset
        self.test_dataset = test_dataset
        self.metrics = metrics
        self.logger = logger
        self.lr = lr
        self.weight_decay = weight_decay
        self.total_epochs = steps
        self.batch_size = batch_size
        self.check_val_every = check_val_every
        self.ema_decay = ema_decay
        self.closs_weight_schedule = closs_weight_schedule
        self.c_lambda = c_lambda
        self.d_lambda = d_lambda
        self.model_save_path = model_save_path
        self.result_save_path = result_save_path
        self.device = device
        self.early_stopping = early_stopping
        self.early_stopping_patience = early_stopping_patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.best_epoch = 0
        
        self.optimizer = torch.optim.AdamW(self.diffusion.parameters(), lr=lr, weight_decay=weight_decay)
        
        if lr_scheduler == 'reduce_lr_on_plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode='min', factor=factor, 
                patience=reduce_lr_patience
            )
        else:
            self.scheduler = None
        
        if ckpt_path:
            self.load_checkpoint(ckpt_path)

    def _run_step(self, x, closs_weight, dloss_weight):
        """Run one training step for TabDiff"""
        self.diffusion.train()
        self.optimizer.zero_grad()

        loss_output = self.diffusion.mixed_loss(x)
        
        if len(loss_output) >= 2:
            dloss, closs = loss_output[0], loss_output[1]
        else:
            raise ValueError(f"Expected at least 2 loss values, got {len(loss_output)}")
        
        loss = dloss_weight * dloss + closs_weight * closs
        loss.backward()
        self.optimizer.step()
        
        return dloss, closs
    
    def _create_loss_plots(self, exp_name):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            os.makedirs("outputs/plots", exist_ok=True)
            
            if not self.loss_history:
                print("No loss history available for plotting")
                return
            
            epochs = [log["epoch"] for log in self.loss_history]
            d_losses = [log.get("losses/d_loss", 0) for log in self.loss_history]
            c_losses = [log.get("losses/c_loss", 0) for log in self.loss_history]
            
            if not epochs:
                print("No epoch data available for plotting")
                return
            
            colors = {
                'discrete': '#1f77b4',      # Blue
                'continuous': '#9467bd',    # Purple  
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
            
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))
            fig.suptitle(f'Training Losses - {exp_name}', fontsize=16, fontweight='bold')
            
            ax1 = axes[0]
            ax1.plot(epochs, d_losses, color=colors['discrete'], linewidth=2.5)
            ax1.set_title('Discrete Loss (Categorical Features)', fontsize=12, fontweight='bold')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Discrete Loss')
            ax1.grid(True, alpha=0.3)
            
            y_min, y_max = calculate_99_percentile_limits(d_losses)
            if y_min is not None and y_max is not None:
                ax1.set_ylim(y_min, y_max)
            
            ax2 = axes[1]
            ax2.plot(epochs, c_losses, color=colors['continuous'], linewidth=2.5)
            ax2.set_title('Continuous Loss (Numerical Features)', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Continuous Loss')
            ax2.grid(True, alpha=0.3)
            
            y_min, y_max = calculate_99_percentile_limits(c_losses)
            if y_min is not None and y_max is not None:
                ax2.set_ylim(y_min, y_max)
            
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

    def compute_loss(self):
        curr_dloss = 0.0
        curr_closs = 0.0
        curr_count = 0
        
        for batch in self.train_iter:
            x = batch.float().to(self.device)
            self.diffusion.eval()
            with torch.no_grad():
                loss_output = self.diffusion.mixed_loss(x)
                
                if len(loss_output) >= 2:
                    dloss, closs = loss_output[0], loss_output[1]
                else:
                    raise ValueError(f"Expected at least 2 loss values, got {len(loss_output)}")
                
            curr_dloss += dloss.item() * len(x)
            curr_closs += closs.item() * len(x)
            curr_count += len(x)
            
        self.diffusion.train()
        return curr_dloss / curr_count, curr_closs / curr_count

    def run_loop(self):
        self._start_time = time.time()
        print_with_bar(f"Starting Training Loop, total epochs = {self.total_epochs}")
        
        if self.early_stopping:
            print(f"Early stopping enabled: patience={self.early_stopping_patience}, min_delta={self.min_delta}")
        
        for epoch in range(1, self.total_epochs + 1):
            if self.closs_weight_schedule == "fixed":
                closs_weight = self.c_lambda
            else:
                closs_weight = self.c_lambda 
            
            dloss_weight = self.d_lambda
            
            epoch_dloss = 0.0
            epoch_closs = 0.0
            num_batches = 0
            
            pbar = tqdm(self.train_iter, desc=f"Epoch {epoch}/{self.total_epochs}")
            
            for batch in pbar:
                x = batch.float().to(self.device)
                
                batch_dloss, batch_closs = self._run_step(x, closs_weight, dloss_weight)
                
                update_ema(self.ema_model.parameters(), self.diffusion._denoise_fn.parameters(), self.ema_decay)
                update_ema(self.ema_num_schedule.parameters(), self.diffusion.num_schedule.parameters(), self.ema_decay)
                update_ema(self.ema_cat_schedule.parameters(), self.diffusion.cat_schedule.parameters(), self.ema_decay)
                
                epoch_dloss += batch_dloss.item()
                epoch_closs += batch_closs.item()
                num_batches += 1
                
                current_lr = self.optimizer.param_groups[0]['lr']
                pbar.set_postfix({
                    'lr': f"{current_lr:.6f}",
                    'DLoss': f"{batch_dloss.item():.3f}",
                    'CLoss': f"{batch_closs.item():.3f}",
                    'Patience': f"{self.patience_counter}/{self.early_stopping_patience}" if self.early_stopping else 'N/A'
                })
            
            # Average losses
            avg_dloss = epoch_dloss / num_batches
            avg_closs = epoch_closs / num_batches
            total_loss = avg_dloss + avg_closs
            
            # Early stopping check
            if self.early_stopping:
                improvement = self.best_loss - total_loss
                if improvement > self.min_delta:
                    self.best_loss = total_loss
                    self.best_epoch = epoch
                    self.patience_counter = 0
                    
                    # Save best model
                    if self.model_save_path:
                        self.save_best_model(epoch, total_loss)
                else:
                    self.patience_counter += 1
                    
                if self.patience_counter >= self.early_stopping_patience:
                    print_with_bar(f"Early stopping triggered! No improvement for {self.early_stopping_patience} epochs")
                    print(f"Best loss: {self.best_loss:.6f} at epoch {self.best_epoch}")
                    break
            
            current_lr = self.optimizer.param_groups[0]['lr']
            self.loss_history.append({
                'epoch': epoch,
                'losses/d_loss': avg_dloss,
                'losses/c_loss': avg_closs,
                'losses/total_loss': total_loss,
                'lr': current_lr,
                'best_loss': self.best_loss,
                'patience': self.patience_counter
            })

            if self.logger:
                log_dict = {
                    'epoch': epoch,
                    'train/dloss': avg_dloss,
                    'train/closs': avg_closs,
                    'train/total_loss': total_loss,
                    'lr': current_lr
                }
                
                if self.early_stopping:
                    log_dict.update({
                        'early_stopping/best_loss': self.best_loss,
                        'early_stopping/patience_counter': self.patience_counter,
                        'early_stopping/best_epoch': self.best_epoch
                    })
                
                self.logger.log(log_dict)
            
            # LR Scheduling
            if self.scheduler:
                self.scheduler.step(total_loss)

            # Save checkpoint
            if epoch % self.check_val_every == 0 or epoch == self.total_epochs:
                self.save_checkpoint(epoch)
        
        total_time = time.time() - self._start_time
        print_with_bar(f"Training completed! Total time: {total_time:.2f}s")
        
        if self.early_stopping:
            print(f"Final stats - Best loss: {self.best_loss:.6f} at epoch {self.best_epoch}")
        
        if self.loss_history:
            self._create_loss_plots(self.exp_name)

    def save_best_model(self, epoch, loss):
        if self.model_save_path is None:
            return
        
        import glob
        best_models = glob.glob(os.path.join(self.model_save_path, 'best_model_*.pt'))
        for model_path in best_models:
            try:
                os.remove(model_path)
            except OSError:
                pass
        
        checkpoint = {
            'epoch': epoch,
            'loss': loss,
            'model_state_dict': self.diffusion.state_dict(),
            'ema_model_state_dict': self.ema_model.state_dict(),
            'ema_num_schedule_state_dict': self.ema_num_schedule.state_dict(),
            'ema_cat_schedule_state_dict': self.ema_cat_schedule.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        
        save_path = os.path.join(self.model_save_path, f'best_model_loss_{loss:.6f}_epoch_{epoch}.pt')
        torch.save(checkpoint, save_path)
        print(f"Saved best model: {save_path}")

    def save_checkpoint(self, epoch):
        if self.model_save_path is None:
            return
            
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.diffusion.state_dict(),
            'ema_model_state_dict': self.ema_model.state_dict(),
            'ema_num_schedule_state_dict': self.ema_num_schedule.state_dict(),
            'ema_cat_schedule_state_dict': self.ema_cat_schedule.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        
        save_path = os.path.join(self.model_save_path, f'model_epoch_{epoch}.pt')
        torch.save(checkpoint, save_path)
        print(f"Saved checkpoint: {save_path}")

    def load_checkpoint(self, ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        self.diffusion.load_state_dict(checkpoint['model_state_dict'])
        self.ema_model.load_state_dict(checkpoint['ema_model_state_dict'])
        self.ema_num_schedule.load_state_dict(checkpoint['ema_num_schedule_state_dict'])
        
        # Handle backward compatibility for checkpoints without categorical schedule
        if 'ema_cat_schedule_state_dict' in checkpoint:
            self.ema_cat_schedule.load_state_dict(checkpoint['ema_cat_schedule_state_dict'])
        else:
            print("Warning: Checkpoint does not contain categorical schedule EMA - using current state")
            
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Loaded checkpoint: {ckpt_path}")
