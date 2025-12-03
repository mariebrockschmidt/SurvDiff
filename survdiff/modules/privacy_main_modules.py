"""
Privacy-compatible main modules for differential privacy training.
This module provides Opacus-compatible versions of the core model components.
"""

from typing import Callable, Union
import torch
import torch.nn as nn
from .privacy_transformer import PrivacyTokenizer, Transformer, Reconstructor

ModuleType = Union[str, Callable[..., nn.Module]]

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels//2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        
        # Handle 2D input by flattening to 1D for ger operation
        if x.dim() > 1:
            original_shape = x.shape
            x = x.flatten()
            x = x.ger(freqs.to(x.dtype))
            x = torch.cat([x.cos(), x.sin()], dim=1)
            # Reshape back
            return x.view(original_shape[0], -1)
        else:
            x = x.ger(freqs.to(x.dtype))
            x = torch.cat([x.cos(), x.sin()], dim=1)
            return x

class MLPDiffusion(nn.Module):
    def __init__(self, d_in, dim_t=512, use_mlp=True):
        super().__init__()
        self.dim_t = dim_t

        self.proj = nn.Linear(d_in, dim_t)

        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2),
            SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            SiLU(),
            nn.Linear(dim_t, d_in),
        ) if use_mlp else nn.Linear(dim_t, d_in)

        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            SiLU(),
            nn.Linear(dim_t, dim_t)
        )
        
        self.use_mlp = use_mlp
    
    def forward(self, x, timesteps):
        emb = self.map_noise(timesteps)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap sin/cos
        emb = self.time_embed(emb)
    
        x = self.proj(x) + emb
        return self.mlp(x)

class PrivacyUniModMLP(nn.Module):
    """
    Privacy-compatible version of UniModMLP that uses PrivacyTokenizer
    instead of the original buffer-based Tokenizer.
    """
    
    def __init__(
            self, d_numerical, categories, num_layers, d_token,
            n_head = 1, factor = 4, bias = True, dim_t=512, use_mlp=True, 
            survival_head=False, **kwargs
        ):
        super().__init__()
        self.d_numerical = d_numerical
        self.categories = categories
        self.survival_head = survival_head

        # Use privacy-compatible tokenizer instead of original
        self.tokenizer = PrivacyTokenizer(d_numerical, categories, d_token, bias = bias)
        self.encoder = Transformer(num_layers, d_token, n_head, d_token, factor)
        d_in = d_token * (d_numerical + len(categories))
        self.mlp = MLPDiffusion(d_in, dim_t=dim_t, use_mlp=use_mlp)
        self.decoder = Transformer(num_layers, d_token, n_head, d_token, factor)
        self.detokenizer = Reconstructor(d_numerical, categories, d_token)
        
        if self.survival_head:
            self.survival_mlp = nn.Sequential(
                nn.Linear(d_in, d_in // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(d_in // 2, d_in // 4),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(d_in // 4, 1) 
            )
        
        self.model = nn.ModuleList([self.tokenizer, self.encoder, self.mlp, self.decoder, self.detokenizer])

    def forward(self, x_num, x_cat, timesteps):
        # Use privacy-compatible tokenizer
        e = self.tokenizer(x_num, x_cat)
        
        decoder_input = e[:, 1:, :]        
        
        y = self.encoder(decoder_input)
        
        y_flat = y.reshape(y.shape[0], -1)
        
        risk_scores = None
        if self.survival_head:
            risk_scores = self.survival_mlp(y_flat) 
        
        pred_y = self.mlp(y_flat, timesteps)
        
        pred_e = self.decoder(pred_y.reshape(*y.shape))
        
        x_num_pred, x_cat_pred = self.detokenizer(pred_e)
        
        x_cat_pred = torch.cat(x_cat_pred, dim=-1) if len(x_cat_pred)>0 else torch.zeros_like(x_cat).to(x_num_pred.dtype)

        if self.survival_head:
            return x_num_pred, x_cat_pred, risk_scores
        else:
            return x_num_pred, x_cat_pred

class Precond(nn.Module):
    def __init__(self, backbone, sigma_data=0.5):
        super().__init__()
        self.backbone = backbone
        self.sigma_data = sigma_data

    def forward(self, x_num, x_cat, sigma):
        c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
        c_out = sigma * self.sigma_data / (sigma**2 + self.sigma_data**2).sqrt()
        c_in = 1 / (self.sigma_data**2 + sigma**2).sqrt()
        c_noise = sigma.log() / 4

        if self.backbone.survival_head:
            x_num_pred, x_cat_pred, risk_scores = self.backbone(c_in * x_num, c_in * x_cat, c_noise)
            return c_skip * x_num + c_out * x_num_pred, c_skip * x_cat + c_out * x_cat_pred, risk_scores
        else:
            x_num_pred, x_cat_pred = self.backbone(c_in * x_num, c_in * x_cat, c_noise)
            return c_skip * x_num + c_out * x_num_pred, c_skip * x_cat + c_out * x_cat_pred

class PrivacyModel(nn.Module):
    """
    Privacy-compatible version of Model that uses PrivacyUniModMLP
    """
    def __init__(
            self, denoise_fn,
            sigma_data=0.5, 
            precond=False, 
            net_conditioning="sigma",
            **kwargs
        ):
        super().__init__()
        self.precond = precond
        if precond:
            self.denoise_fn_D = Precond(
                denoise_fn,
                sigma_data=sigma_data
            )
        else:
            self.denoise_fn_D = denoise_fn

    def forward(self, x_num, x_cat, t, sigma=None):
        if self.precond:
            return self.denoise_fn_D(x_num, x_cat, sigma)
        else:
            return self.denoise_fn_D(x_num, x_cat, t)

class SurvivalHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        return self.mlp(x)

__all__ = ['PrivacyUniModMLP', 'PrivacyModel', 'SurvivalHead']