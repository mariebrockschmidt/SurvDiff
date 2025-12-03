"""
modified from https://github.com/MinkaiXu/TabDiff/tree/main

"""

import torch.nn.functional as F
import torch
import math
import numpy as np
from .noise_schedule import *
from tqdm import tqdm
from itertools import chain

"""
“Our implementation of the continuous-time masked diffusion is inspired by https://arxiv.org/abs/2406.07524's implementation at [https://github.com/kuleshov-group/mdlm], with modifications to support data distributions that include categorical dimensions of different sizes.”
"""

S_churn= 1
S_min=0
S_max=float('inf')
S_noise=1

class UnifiedCtimeDiffusion(torch.nn.Module):
    def __init__(
            self,
            num_classes: np.array,
            num_numerical_features: int,
            denoise_fn,
            y_only_model,
            num_timesteps=1000,
            scheduler='power_mean',
            cat_scheduler='log_linear',
            noise_dist='uniform',
            edm_params={},
            noise_dist_params={},
            noise_schedule_params={},
            sampler_params={},
            survival_config=None, 
            device=torch.device('cpu'),
            **kwargs
        ):

        super(UnifiedCtimeDiffusion, self).__init__()

        self.num_numerical_features = num_numerical_features
        self.num_classes = num_classes # it as a vector [K1, K2, ..., Km]
        self.num_classes_expanded = torch.from_numpy(
            np.concatenate([num_classes[i].repeat(num_classes[i]) for i in range(len(num_classes))])
        ).to(device) if len(num_classes)>0 else torch.tensor([]).to(device).int()
        self.mask_index = torch.tensor(self.num_classes).long().to(device)
        self.neg_infinity = -1000000.0 
        self.num_classes_w_mask = tuple(self.num_classes + 1)

        offsets = np.cumsum(self.num_classes)
        offsets = np.append([0], offsets)
        self.slices_for_classes = []
        for i in range(1, len(offsets)):
            self.slices_for_classes.append(np.arange(offsets[i - 1], offsets[i]))
        self.offsets = torch.from_numpy(offsets).to(device)
        
        offsets = np.cumsum(self.num_classes) + np.arange(1, len(self.num_classes)+1)
        offsets = np.append([0], offsets)
        self.slices_for_classes_with_mask = []
        for i in range(1, len(offsets)):
            self.slices_for_classes_with_mask.append(np.arange(offsets[i - 1], offsets[i]))

        self._denoise_fn = denoise_fn
        self.y_only_model = y_only_model
        self.num_timesteps = num_timesteps
        self.scheduler = scheduler
        self.cat_scheduler = cat_scheduler
        self.noise_dist = noise_dist
        self.edm_params = edm_params
        self.noise_dist_params = noise_dist_params
        self.sampler_params = sampler_params
        if self.num_numerical_features == 0:
            self.sampler_params['stochastic_sampler'] = False
            self.sampler_params['second_order_correction'] = False
        
        self.w_num = 0.0
        self.w_cat = 0.0
        self.num_mask_idx = []
        self.cat_mask_idx = []
        
        self.device = device
        
        # Survival configuration
        self.survival_config = survival_config or {}
        self.use_survival = self.survival_config.get('use_survival', False)
        self.lambda_cox = self.survival_config.get('lambda_cox', 1.0)
        self.duration_pos = self.survival_config.get('duration_pos', None)
        self.event_pos = self.survival_config.get('event_pos', None)
        self.event_pos_in_cat = self.survival_config.get('event_pos_in_cat', None)
        self.duration_pos_in_num = self.survival_config.get('duration_pos_in_num', None)
        
        # Add survival head and adaptive weighting if survival is enabled
        if self.use_survival:
            total_input_features = num_numerical_features + len(num_classes)
            survival_head_input_dim = total_input_features - 2
            
            self.survival_head = torch.nn.Sequential(
                torch.nn.Linear(survival_head_input_dim, 256),
                torch.nn.GELU(),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(256, 128),
                torch.nn.GELU(),
                torch.nn.Dropout(0.2),
                torch.nn.Linear(128, 1)
            )
            
            self.adaptive_cox_weighting = survival_config.get('adaptive_weighting', True)
            self.target_cox_ratio = survival_config.get('target_cox_ratio', 0.2)
            self.ema_momentum = survival_config.get('ema_momentum', 0.99)
            self.max_cox_lambda = survival_config.get('max_cox_lambda', 0.01)
            self.calibration_steps = survival_config.get('calibration_steps', 10)
            self.numerical_stability_eps = 1e-8
            

            self.reduce_cox_loss_long_durations = survival_config.get('reduce_cox_loss_long_durations', False)
            self.cox_reduction_threshold = survival_config.get('cox_reduction_threshold', 0.8)
            self.cox_reduction_alpha = survival_config.get('cox_reduction_alpha', 0.1)
            
            self.register_buffer('cox_loss_ema', torch.tensor(0.0))
            self.register_buffer('diffusion_loss_ema', torch.tensor(0.0))
            self.register_buffer('ema_initialized', torch.tensor(False))
            self.last_adaptive_lambda = 0.0
            
            print(f"Adaptive Cox weighting enabled: target_ratio={self.target_cox_ratio}, "
                  f"max_lambda={self.max_cox_lambda}, momentum={self.ema_momentum}")
            if self.reduce_cox_loss_long_durations:
                print(f"Cox reduction for long durations enabled: threshold={self.cox_reduction_threshold:.1%}, alpha={self.cox_reduction_alpha}")
        else:
            self.survival_head = None
            self.adaptive_cox_weighting = False
        
        if self.scheduler == 'power_mean':
            self.num_schedule = PowerMeanNoise(**noise_schedule_params)
        elif self.scheduler == 'power_mean_per_column':
            self.num_schedule = PowerMeanNoise_PerColumn(num_numerical = num_numerical_features, **noise_schedule_params)
        else:
            raise NotImplementedError(f"The noise schedule--{self.scheduler}-- is not implemented for contiuous data at CTIME ")
        
        if self.cat_scheduler == 'log_linear':
            self.cat_schedule = LogLinearNoise(**noise_schedule_params)
        elif self.cat_scheduler == 'log_linear_per_column':
            self.cat_schedule = LogLinearNoise_PerColumn(num_categories = len(num_classes), **noise_schedule_params)
        else:
            raise NotImplementedError(f"The noise schedule--{self.cat_scheduler}-- is not implemented for discrete data at CTIME ")

    def _cox_loss(self, risk_scores, times, events):
        device = risk_scores.device
        
        risk_scores = risk_scores.squeeze(-1)
        
        event_mask = (events == 1)
        
        if not event_mask.any():
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        event_times = times[event_mask]
        event_risks = risk_scores[event_mask]
        num_events = event_times.shape[0]
        
        weights = torch.ones(num_events, device=device)
        reduce_long_durations = getattr(self, 'reduce_cox_loss_long_durations', False)
        
        if reduce_long_durations:
            cox_reduction_threshold = getattr(self, 'cox_reduction_threshold', 0.8)
            
            if not hasattr(self, '_cox_threshold_cache'):
                self._cox_threshold_cache = None
                self._cox_cache_step = 0
            
            self._cox_cache_step += 1
            
            if self._cox_threshold_cache is None or self._cox_cache_step % 50 == 0:
                sorted_times, _ = torch.sort(times)
                idx = int(cox_reduction_threshold * len(sorted_times))
                self._cox_threshold_cache = sorted_times[min(idx, len(sorted_times) - 1)]
            
            duration_threshold = self._cox_threshold_cache
            
            long_duration_mask = event_times > duration_threshold
            if long_duration_mask.any():
                alpha = getattr(self, 'cox_reduction_alpha', 0.1)
                excess_durations = event_times[long_duration_mask] - duration_threshold
                decay_weights = torch.exp(-alpha * excess_durations)
                weights[long_duration_mask] = torch.clamp(decay_weights, min=0.05, max=1.0)
        
        time_matrix = times.unsqueeze(0)
        event_time_matrix = event_times.unsqueeze(1)
        
        risk_set_mask = time_matrix >= event_time_matrix
        
        risk_matrix = risk_scores.unsqueeze(0).expand(num_events, -1)
        
        masked_risks = torch.where(risk_set_mask, risk_matrix, 
                                  torch.tensor(-float('inf'), device=device))
        
        log_denominators = torch.logsumexp(masked_risks, dim=1)
        
        numerators = event_risks
        
        log_contributions = (numerators - log_denominators) * weights
        
        log_partial_likelihood = log_contributions.sum()
        
        return -log_partial_likelihood



    def _kaplan_meier_estimator(self, times, events):
        device = times.device
        
        sorted_indices = torch.argsort(times)
        sorted_times = times[sorted_indices]
        sorted_events = events[sorted_indices]
        
        unique_times = torch.unique(sorted_times)
        
        km_times = []
        km_probs = []
        survival_prob = 1.0
        
        for t in unique_times:
            at_risk = (sorted_times >= t).sum().float()
            events_at_t = ((sorted_times == t) & (sorted_events == 1)).sum().float()
            
            if at_risk > 0:
                survival_prob = survival_prob * (1 - events_at_t / at_risk)
                km_times.append(t)
                km_probs.append(survival_prob)
        
        if len(km_times) == 0:
            return torch.tensor([0.0], device=device), torch.tensor([1.0], device=device)
        
        return torch.tensor(km_times, device=device), torch.tensor(km_probs, device=device)
    
    def _interpolate_km_prob(self, t, km_times, km_probs):
        if len(km_times) == 0:
            return 1.0
        
        if t <= km_times[0]:
            return 1.0
        elif t >= km_times[-1]:
            return km_probs[-1].item()
        else:
            idx = torch.searchsorted(km_times, t, right=True) - 1
            return km_probs[idx].item()

    def _extract_survival_data(self, x):
        if not hasattr(self, 'duration_pos') or not hasattr(self, 'event_pos'):
            duration_pos = self.survival_config.get('duration_pos', None)
            event_pos = self.survival_config.get('event_pos', None)
            
            if duration_pos is None or event_pos is None:
                raise ValueError("duration_pos and event_pos must be specified in survival_config")
        else:
            duration_pos = self.duration_pos
            event_pos = self.event_pos
        
        times = x[:, duration_pos]
        
        cat_start_idx = self.num_numerical_features
        events = x[:, cat_start_idx + event_pos].long()
            
        return times, events

    def compute_adaptive_cox_lambda(self, diffusion_loss, cox_loss, extra_loss=None):
        current_diffusion_loss = diffusion_loss
        current_cox_loss = cox_loss
        
        if not hasattr(self, 'training_step'):
            self.training_step = 0
        self.training_step += 1
        
        if self.training_step <= self.calibration_steps:
            if not self.ema_initialized:
                self.cox_loss_ema.copy_(current_cox_loss.detach())
                self.diffusion_loss_ema.copy_(current_diffusion_loss.detach())
                self.ema_initialized.copy_(torch.tensor(True))
                return self.max_cox_lambda
            
            self.cox_loss_ema.copy_(
                self.ema_momentum * self.cox_loss_ema + 
                (1 - self.ema_momentum) * current_cox_loss.detach()
            )
            self.diffusion_loss_ema.copy_(
                self.ema_momentum * self.diffusion_loss_ema + 
                (1 - self.ema_momentum) * current_diffusion_loss.detach()
            )
            
            if self.training_step == self.calibration_steps:
                if self.cox_loss_ema > self.numerical_stability_eps:
                    self.fixed_cox_lambda = self.target_cox_ratio * self.diffusion_loss_ema / self.cox_loss_ema
                    self.fixed_cox_lambda = torch.clamp(self.fixed_cox_lambda, min=0.0, max=self.max_cox_lambda)
                else:
                    self.fixed_cox_lambda = self.max_cox_lambda
                
                print(f"Cox calibration complete at step {self.training_step}")
                print(f"   Final λ_cox = {self.fixed_cox_lambda:.6f}")
                print(f"   Based on: L̄_diff = {self.diffusion_loss_ema:.4f}, L̄_cox = {self.cox_loss_ema:.4f}")
                
            return self.max_cox_lambda
        
        else:
            if not hasattr(self, 'fixed_cox_lambda'):
                self.fixed_cox_lambda = torch.tensor(self.max_cox_lambda)
            
            fixed_lambda = self.fixed_cox_lambda if isinstance(self.fixed_cox_lambda, float) else self.fixed_cox_lambda.item()
            self.last_adaptive_lambda = fixed_lambda
            return fixed_lambda



    def extract_covariate_features(self, x_num_clean, x_cat_clean):
        duration_pos = self.survival_config['duration_pos']
        event_pos = self.survival_config['event_pos']
        
        if x_num_clean.shape[1] > 1:
            num_features_masked = torch.cat([
                x_num_clean[:, :duration_pos],
                x_num_clean[:, duration_pos+1:]
            ], dim=1)
        else:
            num_features_masked = torch.empty(x_num_clean.shape[0], 0, device=x_num_clean.device)
        
        if x_cat_clean.shape[1] > 0:
            cat_features = []
            start_idx = 0
            
            for feat_idx, num_cats in enumerate(self.num_classes):
                if feat_idx == event_pos:
                    start_idx += num_cats
                    continue
                    
                end_idx = start_idx + num_cats
                feat_logits = x_cat_clean[:, start_idx:end_idx]
                feat_indices = torch.argmax(feat_logits, dim=1, keepdim=True).float()
                cat_features.append(feat_indices)
                start_idx = end_idx
            
            if cat_features:
                cat_features_masked = torch.cat(cat_features, dim=1)
            else:
                cat_features_masked = torch.empty(x_num_clean.shape[0], 0, device=x_num_clean.device)
        else:
            cat_features_masked = torch.empty(x_num_clean.shape[0], 0, device=x_num_clean.device)
        
        covariate_features = torch.cat([num_features_masked, cat_features_masked], dim=1)
        
        return covariate_features

    def extract_covariate_features_from_input(self, x_num, x_cat):
        duration_pos = self.survival_config['duration_pos']
        event_pos = self.survival_config['event_pos']
        
        if x_num.shape[1] > 1:
            num_features_masked = torch.cat([
                x_num[:, :duration_pos],
                x_num[:, duration_pos+1:]
            ], dim=1)
        else:
            num_features_masked = torch.empty(x_num.shape[0], 0, device=x_num.device)
        
        if x_cat.shape[1] > 1:
            cat_features_masked = torch.cat([
                x_cat[:, :event_pos].float(),
                x_cat[:, event_pos+1:].float()
            ], dim=1)
        else:
            cat_features_masked = torch.empty(x_cat.shape[0], 0, device=x_cat.device)
        
        covariate_features = torch.cat([num_features_masked, cat_features_masked], dim=1)
        
        return covariate_features


    def mixed_loss(self, x):
        b = x.shape[0]
        device = x.device

        x_num = x[:, :self.num_numerical_features]
        x_cat = x[:, self.num_numerical_features:].long()
        
        times, events = None, None
        if self.use_survival:
            times, events = self._extract_survival_data(x)
        
        if self.noise_dist == "uniform_t":
            t = torch.rand(b, device=device, dtype=x_num.dtype)
            t = t[:, None]
            sigma_num = self.num_schedule.total_noise(t)
            sigma_cat = self.cat_schedule.total_noise(t)
            dsigma_cat = self.cat_schedule.rate_noise(t)
        else:
            sigma_num = self.sample_ctime_noise(x)       
            t = self.num_schedule.inverse_to_t(sigma_num)
            while torch.any((t < 0) + (t > 1)):     
                invalid_idx = ((t < 0) + (t > 1)).nonzero().squeeze(-1)
                sigma_num[invalid_idx] = self.sample_ctime_noise(x[:len(invalid_idx)])
                t = self.num_schedule.inverse_to_t(sigma_num)
            assert not torch.any((t < 0) + (t > 1))
            sigma_cat = self.cat_schedule.total_noise(t)
            dsigma_cat = self.cat_schedule.rate_noise(t)
            
        x_num_t = x_num
        if x_num.shape[1] > 0:
            noise = torch.randn_like(x_num)
            sigma_num_expanded = sigma_num.unsqueeze(-1).expand_as(x_num)
            x_num_t = x_num + noise * sigma_num_expanded
        
        move_chance = -torch.expm1(-sigma_cat)
        x_cat_t = x_cat
        x_cat_t_soft = x_cat
        if x_cat.shape[1] > 0:
            is_learnable = self.cat_scheduler == 'log_linear_per_column'
            strategy = 'soft' if is_learnable else 'hard'
            move_chance_expanded = move_chance.unsqueeze(-1).expand_as(x_cat)
            x_cat_t, x_cat_t_soft = self.q_xt(x_cat, move_chance_expanded, strategy=strategy)

        model_output = self._denoise_fn(   
            x_num_t, x_cat_t_soft,
            t.squeeze(), sigma=sigma_num.unsqueeze(-1)
        )
        
        if len(model_output) == 3:
            model_out_num, model_out_cat, risk_scores = model_output
        else:
            model_out_num, model_out_cat = model_output
            risk_scores = None

        d_loss = torch.zeros((1,)).float()
        c_loss = torch.zeros((1,)).float()
        cox_loss = torch.zeros((1,)).float()
        if x_num.shape[1] > 0:
            c_loss = self._edm_loss(model_out_num, x_num, sigma_num)
            
        if x_cat.shape[1] > 0:
            logits = self._subs_parameterization(model_out_cat, x_cat_t)
            d_loss = self._absorbed_closs(logits, x_cat, sigma_cat, dsigma_cat)
        
        if self.use_survival and times is not None and events is not None:
            covariate_features = self.extract_covariate_features(model_out_num, model_out_cat)
            
            if hasattr(self, 'survival_head') and self.survival_head is not None:
                risk_scores = self.survival_head(covariate_features)
                
                cox_loss = self._cox_loss(risk_scores, times, events)
                    
        if self.use_survival and cox_loss.item() > 0:
            if hasattr(self, 'adaptive_cox_weighting') and self.adaptive_cox_weighting:
                d_loss_norm = d_loss.mean()
                c_loss_norm = c_loss.mean()
                cox_loss_norm = cox_loss.mean() 
                
                diffusion_loss_norm = d_loss_norm + c_loss_norm
                
                lambda_cox = self.compute_adaptive_cox_lambda(diffusion_loss_norm, cox_loss_norm, cox_loss_norm)
                
                total_loss = diffusion_loss_norm + lambda_cox * cox_loss_norm
                return total_loss, d_loss_norm, c_loss_norm, cox_loss_norm
            else:
                self.last_adaptive_lambda = self.lambda_cox
                return d_loss.mean(), c_loss.mean(), cox_loss.mean()
        
        if self.use_survival:
            return d_loss.mean(), c_loss.mean(), cox_loss.mean()
        else:
            return d_loss.mean(), c_loss.mean()

    @torch.no_grad()
    def sample(self, num_samples):
        b = num_samples
        device = self.device
        dtype = torch.float32
        
        # Create the chain of t
        t = torch.linspace(0,1,self.num_timesteps, dtype=dtype, device=device)    
        t = t[:, None]
        
        # Compute the chains of sigma
        sigma_num_cur = self.num_schedule.total_noise(t)
        sigma_cat_cur = self.cat_schedule.total_noise(t)
        sigma_num_next = torch.zeros_like(sigma_num_cur)
        sigma_num_next[1:] = sigma_num_cur[0:-1]
        sigma_cat_next = torch.zeros_like(sigma_cat_cur)
        sigma_cat_next[1:] = sigma_cat_cur[0:-1]
        
        # Prepare sigma_hat for stochastic sampling mode
        if self.sampler_params['stochastic_sampler']:
            gamma = min(S_churn / self.num_timesteps, np.sqrt(2) - 1) * (S_min <= sigma_num_cur) * (sigma_num_cur <= S_max)
            sigma_num_hat = sigma_num_cur + gamma * sigma_num_cur
            t_hat = self.num_schedule.inverse_to_t(sigma_num_hat)
            t_hat = torch.min(t_hat, dim=-1, keepdim=True).values    
            zero_gamma = (gamma==0).any()
            t_hat[zero_gamma] = t[zero_gamma]
            out_of_bound = (t_hat > 1).squeeze()
            sigma_num_hat[out_of_bound] = sigma_num_cur[out_of_bound]
            t_hat[out_of_bound] = t[out_of_bound]
            sigma_cat_hat = self.cat_schedule.total_noise(t_hat)
        else:
            t_hat = t
            sigma_num_hat = sigma_num_cur
            sigma_cat_hat = sigma_cat_cur
                
        # Sample priors for the continuous dimensions
        z_norm = torch.randn((b, self.num_numerical_features), device=device) * sigma_num_cur[-1] 
            
        # Sample priors for the discrete dimensions
        has_cat = len(self.num_classes) > 0
        z_cat = torch.zeros((b, 0), device=device).float()     
        if has_cat:
            z_cat = self._sample_masked_prior(
                b,
                len(self.num_classes),
            )
        
        pbar = tqdm(reversed(range(0, self.num_timesteps)), total=self.num_timesteps)
        pbar.set_description(f"Sampling Progress")
        for i in pbar:                  
            z_norm, z_cat, q_xs = self.edm_update(
                z_norm, z_cat, i, 
                t[i], t[i-1] if i > 0 else None, t_hat[i],
                sigma_num_cur[i], sigma_num_next[i], sigma_num_hat[i], 
                sigma_cat_cur[i], sigma_cat_next[i], sigma_cat_hat[i],
            )
        
        assert torch.all(z_cat < self.mask_index)
        sample = torch.cat([z_norm, z_cat], dim=1).cpu()
        return sample
    
    def sample_all(self, num_samples, batch_size, keep_nan_samples=False):        
        b = batch_size

        all_samples = []
        num_generated = 0
        while num_generated < num_samples:
            print(f"Samples left to generate: {num_samples-num_generated}")
            sample = self.sample(b)
            mask_nan = torch.any(sample.isnan(), dim=1)
            if keep_nan_samples:
                sample = sample * (~mask_nan)[:, None]
            else:
                sample = sample[~mask_nan]

            all_samples.append(sample)
            num_generated += sample.shape[0]

        x_gen = torch.cat(all_samples, dim=0)[:num_samples]

        return x_gen

    def sample_survival_aware(self, num_samples, survival_guidance_weight=1.0, batch_size=None):
        if not hasattr(self, 'survival_config') or not self.survival_config.get('use_survival', False):
            print("Warning: Survival config not found, falling back to standard sampling")
            return self.sample_all(num_samples, batch_size or num_samples)
            
        print(f"Generating {num_samples} survival-aware samples...")
        print(f"   Survival guidance weight: {survival_guidance_weight}")
        
        if batch_size is None:
            batch_size = min(num_samples, 500)  # Reasonable default batch size
            
        all_samples = []
        num_generated = 0
        
        while num_generated < num_samples:
            current_batch_size = min(batch_size, num_samples - num_generated)
            print(f"Generating batch: {current_batch_size} samples (total: {num_generated}/{num_samples})")
            
            # Generate survival-aware batch
            batch_samples = self._sample_survival_aware_batch(current_batch_size, survival_guidance_weight)
            
            # Filter out NaN samples
            mask_nan = torch.any(batch_samples.isnan(), dim=1)
            valid_samples = batch_samples[~mask_nan]
            
            if len(valid_samples) > 0:
                all_samples.append(valid_samples)
                num_generated += len(valid_samples)
                print(f"   Generated {len(valid_samples)} valid samples")
            else:
                print("   All samples in batch contained NaN, retrying...")
                
        # Concatenate and trim to exact number requested
        x_gen = torch.cat(all_samples, dim=0)[:num_samples]
        print(f"Successfully generated {len(x_gen)} survival-aware samples")
        
        return x_gen

    def _sample_survival_aware_batch(self, batch_size, survival_guidance_weight):
        b = batch_size
        device = self.device
        dtype = torch.float32
        
        t = torch.linspace(0, 1, self.num_timesteps, dtype=dtype, device=device)
        t = t[:, None]
        
        sigma_num_cur = self.num_schedule.total_noise(t)
        sigma_cat_cur = self.cat_schedule.total_noise(t)
        sigma_num_next = torch.zeros_like(sigma_num_cur)
        sigma_num_next[1:] = sigma_num_cur[0:-1]
        sigma_cat_next = torch.zeros_like(sigma_cat_cur)
        sigma_cat_next[1:] = sigma_cat_cur[0:-1]
        
        # Prepare sigma_hat for stochastic sampling
        if self.sampler_params['stochastic_sampler']:
            gamma = min(S_churn / self.num_timesteps, np.sqrt(2) - 1) * (S_min <= sigma_num_cur) * (sigma_num_cur <= S_max)
            sigma_num_hat = sigma_num_cur + gamma * sigma_num_cur
            t_hat = self.num_schedule.inverse_to_t(sigma_num_hat)
            t_hat = torch.min(t_hat, dim=-1, keepdim=True).values
            zero_gamma = (gamma==0).any()
            t_hat[zero_gamma] = t[zero_gamma]
            out_of_bound = (t_hat > 1).squeeze()
            sigma_num_hat[out_of_bound] = sigma_num_cur[out_of_bound]
            t_hat[out_of_bound] = t[out_of_bound]
            sigma_cat_hat = self.cat_schedule.total_noise(t_hat)
        else:
            t_hat = t
            sigma_num_hat = sigma_num_cur
            sigma_cat_hat = sigma_cat_cur
        
        z_norm = torch.randn((b, self.num_numerical_features), device=device) * sigma_num_cur[-1]
        
        has_cat = len(self.num_classes) > 0
        z_cat = torch.zeros((b, 0), device=device).float()
        if has_cat:
            z_cat = self._sample_masked_prior(b, len(self.num_classes))
        
        pbar = tqdm(reversed(range(0, self.num_timesteps)), total=self.num_timesteps)
        pbar.set_description("Survival-Aware Sampling")
        
        for i in pbar:
            z_norm, z_cat, q_xs = self._edm_update_survival_aware(
                z_norm, z_cat, i,
                t[i], t[i-1] if i > 0 else None, t_hat[i],
                sigma_num_cur[i], sigma_num_next[i], sigma_num_hat[i],
                sigma_cat_cur[i], sigma_cat_next[i], sigma_cat_hat[i],
                survival_guidance_weight
            )
        
        assert torch.all(z_cat < self.mask_index)
        sample = torch.cat([z_norm, z_cat], dim=1).cpu()
        return sample

    def _edm_update_survival_aware(
        self, x_num_cur, x_cat_cur, i,
        t_cur, t_next, t_hat,
        sigma_num_cur, sigma_num_next, sigma_num_hat,
        sigma_cat_cur, sigma_cat_next, sigma_cat_hat,
        survival_guidance_weight
    ):
        cfg = self.y_only_model is not None
        b = x_num_cur.shape[0]
        has_cat = len(self.num_classes) > 0
        
        x_num_hat = x_num_cur + (sigma_num_hat ** 2 - sigma_num_cur ** 2).sqrt() * S_noise * torch.randn_like(x_num_cur)
        move_chance = -torch.expm1(sigma_cat_cur - sigma_cat_hat)
        x_cat_hat, _ = self.q_xt(x_cat_cur, move_chance) if has_cat else (x_cat_cur, x_cat_cur)
        
        x_cat_hat_oh = self.to_one_hot(x_cat_hat).to(x_num_hat.dtype) if has_cat else x_cat_hat
        denoise_output = self._denoise_fn(
            x_num_hat.float(), x_cat_hat_oh,
            t_hat.squeeze().repeat(b), sigma=sigma_num_hat.unsqueeze(0).repeat(b,1)
        )
        
        if len(denoise_output) == 3:
            denoised, raw_logits, risk_scores = denoise_output
            
            if survival_guidance_weight > 0:
                denoised = self._apply_survival_guidance(
                    denoised, risk_scores, x_num_hat, x_cat_hat, 
                    survival_guidance_weight, sigma_num_hat
                )
        else:
            denoised, raw_logits = denoise_output
        
        is_bin_class = len(self.num_mask_idx) == 0
        is_learnable = self.scheduler == "power_mean_per_column"
        if cfg:
            if not is_learnable:
                sigma_cond = sigma_num_hat
            else:
                if is_bin_class:
                    sigma_cond = (0.002 ** (1/7) + t_hat * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
                else:
                    sigma_cond = sigma_num_hat[self.num_mask_idx]
            y_num_hat = x_num_hat.float()[:, self.num_mask_idx]
            idx = list(chain(*[self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]))
            y_cat_hat = x_cat_hat_oh[:,idx]
            y_only_denoised, y_only_raw_logits = self.y_only_model(
                y_num_hat, y_cat_hat,
                t_hat.squeeze().repeat(b), sigma=sigma_cond.unsqueeze(0).repeat(b,1)
            )
            
            denoised[:, self.num_mask_idx] *= 1 + self.w_num
            denoised[:, self.num_mask_idx] -= self.w_num*y_only_denoised
            
            mask_logit_idx = [self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]
            mask_logit_idx = np.concatenate(mask_logit_idx) if len(mask_logit_idx)>0 else np.array([])
            
            raw_logits[:, mask_logit_idx] *= 1 + self.w_cat
            raw_logits[:, mask_logit_idx] -= self.w_cat*y_only_raw_logits
        
        d_cur = (x_num_hat - denoised) / sigma_num_hat
        x_num_next = x_num_hat + (sigma_num_next - sigma_num_hat) * d_cur
        
        x_cat_next = x_cat_cur
        q_xs = torch.zeros_like(x_cat_cur).float()
        if has_cat:
            logits = self._subs_parameterization(raw_logits, x_cat_hat)
            alpha_t = torch.exp(-sigma_cat_hat).unsqueeze(0).repeat(b,1)
            alpha_s = torch.exp(-sigma_cat_next).unsqueeze(0).repeat(b,1)
            x_cat_next, q_xs = self._mdlm_update(logits, x_cat_hat, alpha_t, alpha_s)
        
        if self.sampler_params['second_order_correction'] and i > 0:
            x_cat_hat_oh = self.to_one_hot(x_cat_hat).to(x_num_next.dtype) if has_cat else x_cat_hat
            denoise_output = self._denoise_fn(
                x_num_next.float(), x_cat_hat_oh,
                t_next.squeeze().repeat(b), sigma=sigma_num_next.unsqueeze(0).repeat(b,1)
            )
            
            if len(denoise_output) == 3:
                denoised, raw_logits, risk_scores = denoise_output
                
                if survival_guidance_weight > 0:
                    denoised = self._apply_survival_guidance(
                        denoised, risk_scores, x_num_next, x_cat_hat,
                        survival_guidance_weight, sigma_num_next
                    )
            else:
                denoised, raw_logits = denoise_output
            
            if cfg:
                if not is_learnable:
                    sigma_cond = sigma_num_next
                else:
                    if is_bin_class:
                        sigma_cond = (0.002 ** (1/7) + t_next * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
                    else:
                        sigma_cond = sigma_num_next[self.num_mask_idx]
                y_num_next = x_num_next.float()[:, self.num_mask_idx]
                idx = list(chain(*[self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]))
                y_cat_hat = x_cat_hat_oh[:, idx]
                y_only_denoised, y_only_raw_logits = self.y_only_model(
                    y_num_next, y_cat_hat,
                    t_next.squeeze().repeat(b), sigma=sigma_cond.unsqueeze(0).repeat(b,1)
                )
                
                denoised[:, self.num_mask_idx] *= 1 + self.w_num
                denoised[:, self.num_mask_idx] -= self.w_num*y_only_denoised
                
                mask_logit_idx = [self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]
                mask_logit_idx = np.concatenate(mask_logit_idx) if len(mask_logit_idx)>0 else np.array([])
                
                raw_logits[:, mask_logit_idx] *= 1 + self.w_cat
                raw_logits[:, mask_logit_idx] -= self.w_cat*y_only_raw_logits
            
            d_prime = (x_num_next - denoised) / sigma_num_next
            x_num_next = x_num_hat + (sigma_num_next - sigma_num_hat) * (d_cur + d_prime) / 2
        
        return x_num_next, x_cat_next, q_xs

    def _apply_survival_guidance(self, denoised, risk_scores, x_num, x_cat, guidance_weight, sigma):
        if risk_scores is None:
            return denoised
            
        has_cat = len(self.num_classes) > 0
        if has_cat:
            x_cat_oh = self.to_one_hot(x_cat).to(denoised.dtype)
            current_state = torch.cat([x_num, x_cat_oh], dim=1)
        else:
            current_state = x_num
            
        with torch.enable_grad():
            current_state.requires_grad_(True)
            
            denoise_output = self._denoise_fn(
                current_state[:, :self.num_numerical_features], 
                current_state[:, self.num_numerical_features:] if has_cat else torch.empty(0),
                torch.zeros(current_state.shape[0], device=current_state.device),
                sigma=torch.zeros(current_state.shape[0], 1, device=current_state.device)
            )
            
            if len(denoise_output) == 3:
                _, _, current_risk = denoise_output
                
                risk_penalty = torch.mean(torch.abs(current_risk)) + 0.1 * torch.var(current_risk)
                risk_grad = torch.autograd.grad(risk_penalty, current_state, retain_graph=False)[0]
                
                survival_guidance = -guidance_weight * risk_grad[:, :self.num_numerical_features] * sigma
                
                guided_denoised = denoised + survival_guidance
                
                return guided_denoised
        
        return denoised
    
    def q_xt(self, x, move_chance, strategy='hard'):
        if strategy == 'hard':
            move_indices = torch.rand(
            * x.shape, device=x.device) < move_chance
            xt = torch.where(move_indices, self.mask_index, x)
            xt_soft = self.to_one_hot(xt).to(move_chance.dtype)
            return xt, xt_soft
        elif strategy == 'soft':
            bs = x.shape[0]
            xt_soft = torch.zeros(bs, torch.sum(self.mask_index+1), device=x.device)
            xt = torch.zeros_like(x)
            for i in range(len(self.num_classes)):
                slice_i = self.slices_for_classes_with_mask[i]
                prob_i = torch.zeros(bs, 2, device=x.device)
                prob_i[:,0] = 1-move_chance[:,i]
                prob_i[:,-1] = move_chance[:,i]
                log_prob_i = torch.log(prob_i)
                soft_sample_i = F.gumbel_softmax(log_prob_i, tau=0.01, hard=True)
                idx = torch.stack((x[:,i]+slice_i[0], torch.ones_like(x[:,i])*slice_i[-1]), dim=-1)
                xt_soft[torch.arange(len(idx)).unsqueeze(1), idx] = soft_sample_i
                xt[:, i] = torch.where(soft_sample_i[:,1] > soft_sample_i[:,0], self.mask_index[i], x[:,i])
            return xt, xt_soft
    
    
    def _subs_parameterization(self, unormalized_prob, xt):
        unormalized_prob = self.pad(unormalized_prob, self.neg_infinity)
        
        unormalized_prob[:, range(unormalized_prob.shape[1]), self.mask_index] += self.neg_infinity
        
        logits = unormalized_prob - torch.logsumexp(unormalized_prob, dim=-1,
                                        keepdim=True)
        unmasked_indices = (xt != self.mask_index)
        logits[unmasked_indices] = self.neg_infinity 
        logits[unmasked_indices, xt[unmasked_indices]] = 0
        return logits
    
    def pad(self, x, pad_value):
        splited = torch.split(x, self.num_classes_w_mask, dim=-1)
        max_K = max(self.num_classes_w_mask)
        padded_ = [
            torch.cat((
                t, 
                pad_value*torch.ones(*(t.shape[:-1]), max_K-t.shape[-1], dtype=t.dtype, device=t.device)
            ), dim=-1) 
        for t in splited]
        out = torch.stack(padded_, dim=-2)
        return out
    
    def to_one_hot(self, x_cat):
        x_cat_oh = torch.cat(
            [F.one_hot(x_cat[:, i], num_classes=self.num_classes[i]+1,) for i in range(len(self.num_classes))], 
            dim=-1
        )
        return x_cat_oh
    
    def _absorbed_closs(self, model_output, x0, sigma, dsigma):
        log_p_theta = torch.gather(
            model_output, -1, x0[:, :, None]
        ).squeeze(-1)
        alpha = torch.exp(-sigma)
        if self.cat_scheduler in ['log_linear_unified', 'log_linear_per_column']:
            elbo_weight = - dsigma / torch.expm1(sigma)
        else:
            elbo_weight = -1/(1-alpha)
        
        elbo_weight_expanded = elbo_weight.unsqueeze(-1).expand_as(log_p_theta)
        loss = elbo_weight_expanded * log_p_theta
        return loss
    
    def _sample_masked_prior(self, *batch_dims):
        return self.mask_index[None,:] * torch.ones(    
        * batch_dims, dtype=torch.int64, device=self.mask_index.device)
        
    def _mdlm_update(self, log_p_x0, x, alpha_t, alpha_s):
        move_chance_t = 1 - alpha_t
        move_chance_s = 1 - alpha_s     
        move_chance_t = move_chance_t.unsqueeze(-1)
        move_chance_s = move_chance_s.unsqueeze(-1)
        assert move_chance_t.ndim == log_p_x0.ndim
        q_xs = log_p_x0.exp() * (move_chance_t
                                - move_chance_s)
        q_xs[:, range(q_xs.shape[1]), self.mask_index] = move_chance_s[:, :, 0]
        
        dummy_mask = torch.tensor([[(1 if i <= mask_idx else 0) for i in range(max(self.mask_index+1))] for mask_idx in self.mask_index], device=q_xs.device)
        dummy_mask = torch.ones_like(q_xs) * dummy_mask
        q_xs *= dummy_mask
        
        _x = self._sample_categorical(q_xs)

        copy_flag = (x != self.mask_index).to(x.dtype)
        
        z_cat = copy_flag * x + (1 - copy_flag) * _x
        return copy_flag * x + (1 - copy_flag) * _x, q_xs

    def _sample_categorical(self, categorical_probs):
        gumbel_norm = (
            1e-10
            - (torch.rand_like(categorical_probs) + 1e-10).log())
        return (categorical_probs / gumbel_norm).argmax(dim=-1)
    
    def sample_ctime_noise(self, batch):
        if self.noise_dist == 'log_norm':
            rnd_normal = torch.randn(batch.shape[0], device=batch.device)
            sigma = (rnd_normal * self.noise_dist_params['P_std'] + self.noise_dist_params['P_mean']).exp()
        else:
            raise NotImplementedError(f"The noise distribution--{self.noise_dist}-- is not implemented for CTIME ")
        return sigma

    def _edm_loss(self, D_yn, y, sigma):
        weight = (sigma ** 2 + self.edm_params['sigma_data'] ** 2) / (sigma * self.edm_params['sigma_data']) ** 2
        
        weight_expanded = weight.unsqueeze(-1).expand_as(D_yn)
        target = y
        loss = weight_expanded * ((D_yn - target) ** 2)

        return loss
    
    def edm_update(
            self, x_num_cur, x_cat_cur, i, 
            t_cur, t_next, t_hat,
            sigma_num_cur, sigma_num_next, sigma_num_hat, 
            sigma_cat_cur, sigma_cat_next, sigma_cat_hat, 
        ):
        cfg = self.y_only_model is not None
        
        b = x_num_cur.shape[0]
        has_cat = len(self.num_classes) > 0
        
        x_num_hat = x_num_cur + (sigma_num_hat ** 2 - sigma_num_cur ** 2).sqrt() * S_noise * torch.randn_like(x_num_cur)
        move_chance = -torch.expm1(sigma_cat_cur - sigma_cat_hat)
        x_cat_hat, _ = self.q_xt(x_cat_cur, move_chance) if has_cat else (x_cat_cur, x_cat_cur)
        x_cat_hat_oh = self.to_one_hot(x_cat_hat).to(x_num_hat.dtype) if has_cat else x_cat_hat
        denoise_output = self._denoise_fn(
            x_num_hat.float(), x_cat_hat_oh,
            t_hat.squeeze().repeat(b), sigma=sigma_num_hat.unsqueeze(0).repeat(b,1) 
        )
        
        if len(denoise_output) == 3:
            denoised, raw_logits, _ = denoise_output 
        else:
            denoised, raw_logits = denoise_output
        
        is_bin_class = len(self.num_mask_idx) == 0
        is_learnable = self.scheduler=="power_mean_per_column"
        if cfg:
            if not is_learnable:
                sigma_cond = sigma_num_hat
            else:
                if is_bin_class:
                    sigma_cond = (0.002 ** (1/7) + t_hat * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
                else:
                    sigma_cond = sigma_num_hat[self.num_mask_idx]
            y_num_hat = x_num_hat.float()[:, self.num_mask_idx]
            idx = list(chain(*[self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]))
            y_cat_hat = x_cat_hat_oh[:,idx]
            y_only_denoised, y_only_raw_logits = self.y_only_model(
                y_num_hat, 
                y_cat_hat,
                t_hat.squeeze().repeat(b), sigma=sigma_cond.unsqueeze(0).repeat(b,1)  # sigma accepts (bs, K_num)
            )
            
            denoised[:, self.num_mask_idx] *= 1 + self.w_num
            denoised[:, self.num_mask_idx] -= self.w_num*y_only_denoised
            
            mask_logit_idx = [self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]
            mask_logit_idx = np.concatenate(mask_logit_idx) if len(mask_logit_idx)>0 else np.array([])
            
            raw_logits[:, mask_logit_idx] *= 1 + self.w_cat
            raw_logits[:, mask_logit_idx] -= self.w_cat*y_only_raw_logits
        
        d_cur = (x_num_hat - denoised) / sigma_num_hat
        x_num_next = x_num_hat + (sigma_num_next - sigma_num_hat) * d_cur
        
        x_cat_next = x_cat_cur
        q_xs = torch.zeros_like(x_cat_cur).float()
        if has_cat:
            logits = self._subs_parameterization(raw_logits, x_cat_hat)
            alpha_t = torch.exp(-sigma_cat_hat).unsqueeze(0).repeat(b,1)
            alpha_s = torch.exp(-sigma_cat_next).unsqueeze(0).repeat(b,1)
            x_cat_next, q_xs = self._mdlm_update(logits, x_cat_hat, alpha_t, alpha_s)
        
        if self.sampler_params['second_order_correction']:
            if i > 0:
                x_cat_hat_oh = self.to_one_hot(x_cat_hat).to(x_num_next.dtype) if has_cat else x_cat_hat
                denoise_output = self._denoise_fn(
                    x_num_next.float(), x_cat_hat_oh,
                    t_next.squeeze().repeat(b), sigma=sigma_num_next.unsqueeze(0).repeat(b,1)
                )
                
                if len(denoise_output) == 3:
                    denoised, raw_logits, _ = denoise_output 
                else:
                    denoised, raw_logits = denoise_output
                if cfg:
                    if not is_learnable:
                        sigma_cond = sigma_num_next
                    else:
                        if is_bin_class:
                            sigma_cond = (0.002 ** (1/7) + t_next * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
                        else:
                            sigma_cond = sigma_num_next[self.num_mask_idx]
                    y_num_next = x_num_next.float()[:, self.num_mask_idx]
                    idx = list(chain(*[self.slices_for_classes_with_mask[i] for i in self.cat_mask_idx]))
                    y_cat_hat = x_cat_hat_oh[:, idx]
                    y_only_denoised, y_only_raw_logits = self.y_only_model(
                        y_num_next,
                        y_cat_hat,
                        t_next.squeeze().repeat(b), sigma=sigma_cond.unsqueeze(0).repeat(b,1)  # sigma accepts (bs, K_num)
                    )
                    denoised[:, self.num_mask_idx] *= 1 + self.w_num
                    denoised[:, self.num_mask_idx] -= self.w_num*y_only_denoised
                
                d_prime = (x_num_next - denoised) / sigma_num_next
                x_num_next = x_num_hat + (sigma_num_next - sigma_num_hat) * (0.5 * d_cur + 0.5 * d_prime)
        
        return x_num_next, x_cat_next, q_xs


    def sample_impute(self, x_num, x_cat, num_mask_idx, cat_mask_idx, resample_rounds, impute_condition, w_num, w_cat):
        self.w_num = w_num
        self.w_cat = w_cat
        self.num_mask_idx = num_mask_idx
        self.cat_mask_idx = cat_mask_idx
        
        b = x_num.size(0)
        device = self.device
        dtype = torch.float32

        # Create masks, true for the missing columns
        num_mask = [i in num_mask_idx for i in range(self.num_numerical_features)]
        cat_mask = [i in cat_mask_idx for i in range(len(self.num_classes))]
        num_mask = torch.tensor(num_mask).to(x_num.device).to(x_num.dtype)
        cat_mask = torch.tensor(cat_mask).to(x_cat.device).to(x_cat.dtype)

        t = torch.linspace(0,1,self.num_timesteps, dtype=dtype, device=device)     
        t = t[:, None]
        
        # Compute the chains of sigma
        sigma_num_cur = self.num_schedule.total_noise(t)
        sigma_cat_cur = self.cat_schedule.total_noise(t)
        sigma_num_next = torch.zeros_like(sigma_num_cur)
        sigma_num_next[1:] = sigma_num_cur[0:-1]
        sigma_cat_next = torch.zeros_like(sigma_cat_cur)
        sigma_cat_next[1:] = sigma_cat_cur[0:-1]
        
        # Prepare sigma_hat for stochastic sampling mode
        if self.sampler_params['stochastic_sampler']:
            gamma = min(S_churn / self.num_timesteps, np.sqrt(2) - 1) * (S_min <= sigma_num_cur) * (sigma_num_cur <= S_max)
            sigma_num_hat = sigma_num_cur + gamma * sigma_num_cur
            t_hat = self.num_schedule.inverse_to_t(sigma_num_hat)
            t_hat = torch.min(t_hat, dim=-1, keepdim=True).values   
            zero_gamma = (gamma==0).any()
            t_hat[zero_gamma] = t[zero_gamma]
            out_of_bound = (t_hat > 1).squeeze()
            sigma_num_hat[out_of_bound] = sigma_num_cur[out_of_bound]
            t_hat[out_of_bound] = t[out_of_bound]
            sigma_cat_hat = self.cat_schedule.total_noise(t_hat)
        else:
            t_hat = t
            sigma_num_hat = sigma_num_cur
            sigma_cat_hat = sigma_cat_cur

        # Sample priors for the continuous dimensions
        if impute_condition == "x_t":
            z_norm = x_num + torch.randn((b, self.num_numerical_features), device=device) * sigma_num_cur[-1]   
        elif impute_condition == "x_0":
            z_norm = x_num
            
        # Sample priors for the discrete dimensions
        has_cat = len(self.num_classes) > 0
        z_cat = torch.zeros((b, 0), device=device).float()     
        if has_cat:
            if impute_condition == "x_t":
                z_cat = self._sample_masked_prior(
                    b,
                    len(self.num_classes),
                )   # z_{t_max} is still all pushed to [MASK]
            elif impute_condition == "x_0":
                z_cat = x_cat
        
        pbar = tqdm(reversed(range(0, self.num_timesteps)), total=self.num_timesteps)
        pbar.set_description(f"Sampling Progress")
        for i in pbar:
            for u in range (resample_rounds):
                # Get known parts by Forward Flow
                if impute_condition == "x_t":
                    z_norm_known = x_num + torch.randn((b, self.num_numerical_features), device=device) * sigma_num_next[i]
                    move_chance = 1 - torch.exp(-sigma_cat_next[i]) if i < (self.num_timesteps-1) else torch.ones_like(sigma_cat_next[i])     # force move_chance to be 1 for the first iteration
                    z_cat_known, _ = self.q_xt(x_cat, move_chance)
                elif impute_condition == "x_0":
                    z_norm_known = x_num
                    z_cat_known = x_cat
                
                # Get unknown by Reverse Step
                z_norm_unknown, z_cat_unknown, q_xs = self.edm_update(
                    z_norm, z_cat, i, 
                    t[i], t[i-1] if i > 0 else None, t_hat[i],
                    sigma_num_cur[i], sigma_num_next[i], sigma_num_hat[i], 
                    sigma_cat_cur[i], sigma_cat_next[i], sigma_cat_hat[i],
                )
                z_norm = (1 - num_mask)  * z_norm_known + num_mask * z_norm_unknown
                z_cat = (1 - cat_mask) * z_cat_known + cat_mask * z_cat_unknown

                # Resample x_t from x_{t-1} by Foward Step
                if u < resample_rounds-1:
                    z_norm = z_norm + (sigma_num_cur[i] ** 2 - sigma_num_next[i] ** 2).sqrt() * S_noise * torch.randn_like(z_norm)
                    move_chance = -torch.expm1(sigma_cat_next[i] - sigma_cat_cur[i])
                    z_cat, _ = self.q_xt(z_cat, move_chance)
        
        sample = torch.cat([z_norm, z_cat], dim=1).cpu()
        return sample
    