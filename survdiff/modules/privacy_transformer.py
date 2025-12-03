"""
Opacus-compatible transformer modules for privacy-preserving training.
This module provides drop-in replacements for the original transformer components
that are compatible with differential privacy frameworks like Opacus.
"""

import math
import torch
import torch.nn as nn
import torch.nn.init as nn_init
from torch import Tensor
from .transformer import MultiheadAttention, Transformer, Reconstructor

class PrivacyTokenizer(nn.Module):
    """
    Opacus-compatible version of the Tokenizer that uses standard PyTorch operations
    instead of buffer indexing. Maintains exact same functionality as original Tokenizer.
    """

    def __init__(self, d_numerical, categories, d_token, bias):
        super().__init__()
        if categories is None:
            d_bias = d_numerical
            self.category_embeddings = None
            self.categories = None
        else:
            d_bias = d_numerical + len(categories)
            # Use ModuleList of embeddings instead of buffer-based indexing
            self.category_embeddings = nn.ModuleList([
                nn.Embedding(num_embeddings=cat_size, embedding_dim=d_token)
                for cat_size in categories
            ])
            self.categories = categories

        # take [CLS] token into account
        self.weight = nn.Parameter(Tensor(d_numerical + 1, d_token))
        self.bias = nn.Parameter(Tensor(d_bias, d_token)) if bias else None
        
        # The initialization is inspired by nn.Linear
        nn_init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn_init.kaiming_uniform_(self.bias, a=math.sqrt(5))
            
        # Initialize categorical embeddings with same distribution as original
        if self.category_embeddings is not None:
            for embedding in self.category_embeddings:
                nn_init.kaiming_uniform_(embedding.weight, a=math.sqrt(5))

    @property
    def n_tokens(self):
        return len(self.weight) + (
            0 if self.category_embeddings is None else len(self.category_embeddings)
        )

    def forward(self, x_num, x_cat):
        x_some = x_num if x_cat is None else x_cat
        assert x_some is not None
        
        # Add CLS token to numerical features
        x_num = torch.cat(
            [torch.ones(len(x_some), 1, device=x_some.device)]  # [CLS]
            + ([] if x_num is None else [x_num]),
            dim=1,
        )
    
        # Process numerical features (including CLS)
        x = self.weight[None] * x_num[:, :, None]

        # Process categorical features using separate embeddings
        if x_cat is not None and self.category_embeddings is not None:
            for i, embedding in enumerate(self.category_embeddings):
                if i < x_cat.shape[1]:
                    # Use standard embedding lookup (Opacus-compatible)
                    cat_indices = x_cat[:, i].long()
                    cat_embedding = embedding(cat_indices)
                    x = torch.cat([x, cat_embedding.unsqueeze(1)], dim=1)
        
        # Add bias if present
        if self.bias is not None:
            bias = torch.cat(
                [
                    torch.zeros(1, self.bias.shape[1], device=x.device),
                    self.bias,
                ]
            )
            x = x + bias[None]

        return x


# For convenience, provide the same interface
__all__ = ['PrivacyTokenizer', 'MultiheadAttention', 'Transformer', 'Reconstructor']