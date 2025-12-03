import torch
import numpy as np
import pandas as pd
import json
import argparse
from pathlib import Path

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils_train import SurvDiffDataset
from models.unified_ctime_diffusion import UnifiedCtimeDiffusion
from modules.main_modules import Model, UniModMLP
    

def parse_args():
    p = argparse.ArgumentParser(description="Sampling from trained SurvDiff model")
    p.add_argument("--model_path", type=str, required=True, help="Path to trained model checkpoint")
    p.add_argument("--dataset", type=str, required=True, help="Dataset name")
    p.add_argument("--num_samples", type=int, default=1000, help="Number of samples to generate")
    p.add_argument("--output_path", type=str, required=True, help="Output CSV file path (suggest: outputs/generated_data/filename.csv)")
    p.add_argument("--batch_size", type=int, default=1000, help="Batch size for sampling")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--administrativecensoring", action="store_true", 
                   help="Apply administrative censoring: cap survival times to study length and set events to censored for capped times")
    return p.parse_args()

def load_pretrained_model(model_path, dataset, device):
    
    
    info_path = f'data/{dataset}/info.json'
    with open(info_path, 'r') as f:
        info = json.load(f)
    
    train_data = SurvDiffDataset(
        info['name'], f"data/{info['name']}", info, 
        isTrain=True, 
        dequant_dist='none', 
        int_dequant_factor=0.0
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    
    if 'denoise_fn' in checkpoint:
        denoise_state_dict = checkpoint['denoise_fn']
        num_schedule_state_dict = checkpoint['num_schedule'] 
        cat_schedule_state_dict = checkpoint['cat_schedule']
    elif 'ema_model_state_dict' in checkpoint:
        denoise_state_dict = checkpoint['ema_model_state_dict']
        num_schedule_state_dict = checkpoint['ema_num_schedule_state_dict']
        cat_schedule_state_dict = None  
    elif 'model_state_dict' in checkpoint:
        denoise_state_dict = checkpoint['model_state_dict']
        num_schedule_state_dict = None
        cat_schedule_state_dict = None
    else:
        raise ValueError(f"Unknown checkpoint format. Available keys: {list(checkpoint.keys())}")
    
    
    d_numerical, categories = train_data.d_numerical, train_data.categories
    
    tokenizer_weight_keys = [k for k in denoise_state_dict.keys() if 'tokenizer.weight' in k and 'cat_weight' not in k]
    if tokenizer_weight_keys:
        d_token = denoise_state_dict[tokenizer_weight_keys[0]].shape[1]
    else:
        d_token = 4 
    
    attention_keys = [k for k in denoise_state_dict.keys() if 'attention.W_q.weight' in k]
    if attention_keys:
        attention_dim = denoise_state_dict[attention_keys[0]].shape[0]
        if attention_dim != d_token:
            d_token = attention_dim
    
    backbone = UniModMLP(
        d_numerical=d_numerical,
        categories=categories,
        survival_head=False, 
        num_layers=2, 
        d_token=int(d_token), 
        n_head=1, 
        factor=32, 
        bias=True, 
        dim_t=1024, 
        use_mlp=True
    )
    model = Model(backbone, precond=True, sigma_data=1.0, net_conditioning='sigma')
    
    
    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,
        survival_config={'use_survival': False},  
        num_timesteps=50,
        scheduler='power_mean',
        sampler_params={
            'stochastic_sampler': True,
            'second_order_correction': False
        },
        cat_scheduler='log_linear',
        noise_dist='uniform_t',
        device=device,
    )
    
    filtered_state_dict = {k: v for k, v in denoise_state_dict.items() 
                          if not k.startswith('survival_mlp')}
    
    diffusion._denoise_fn.load_state_dict(filtered_state_dict, strict=False)
    
    if num_schedule_state_dict is not None:
        diffusion.num_schedule.load_state_dict(num_schedule_state_dict)
    if cat_schedule_state_dict is not None:
        diffusion.cat_schedule.load_state_dict(cat_schedule_state_dict)
    
    diffusion = diffusion.to(device)
    diffusion.eval()
    
    return diffusion, train_data, info

def sample_data(diffusion, num_samples, batch_size, device):
    
    diffusion.eval()
    
    
    # Generate samples in batches
    all_samples = []
    num_generated = 0
    
    with torch.no_grad():
        while num_generated < num_samples:
            current_batch_size = min(batch_size, num_samples - num_generated)
            print(f"Generating batch {len(all_samples) + 1}, samples {num_generated + 1}-{num_generated + current_batch_size}")
            
            # Sample from model
            samples = diffusion.sample(current_batch_size)
            
            valid_mask = ~torch.any(samples.isnan(), dim=1)
            valid_samples = samples[valid_mask]
            
            if len(valid_samples) > 0:
                all_samples.append(valid_samples)
                num_generated += len(valid_samples)
            else:
                print("Warning: No valid samples in this batch, retrying...")
    
    synthetic_data = torch.cat(all_samples, dim=0)[:num_samples]
    
    return synthetic_data

def convert_to_dataframe(synthetic_data, dataset, info, apply_admin_censoring=False):
    
    train_data = SurvDiffDataset(
        dataset, f"data/{dataset}", info, 
        isTrain=True, 
        dequant_dist='none', 
        int_dequant_factor=0.0
    )
    
    num_inverse = train_data.num_inverse
    cat_inverse = train_data.cat_inverse
    
    n_num_feat = len(info['num_col_idx'])
    n_cat_feat = len(info['cat_col_idx'])
    
    syn_num_features = synthetic_data[:, :n_num_feat]
    syn_cat_features = synthetic_data[:, n_num_feat:n_num_feat + n_cat_feat]
    
    syn_num = num_inverse(syn_num_features).astype(np.float32)
    syn_cat = cat_inverse(syn_cat_features).astype(np.int32)
    
    original_data_path = info['data_path']
    original_df = pd.read_csv(original_data_path)
    duration_col_name = info['column_names'][info['duration_col_idx']]
    max_observed_duration = original_df[duration_col_name].max()
    min_observed_duration = original_df[duration_col_name].min()
    
    syn_df = pd.DataFrame()
    
    for i, col_idx in enumerate(info['num_col_idx']):
        col_name = info['column_names'][col_idx]
        if col_idx == info['duration_col_idx']:
            raw_duration = np.exp(syn_num[:, i])
            
            if apply_admin_censoring:
                clipped_duration = np.clip(raw_duration, min_observed_duration, max_observed_duration)
                syn_df[col_name] = clipped_duration
                
            else:
                syn_df[col_name] = raw_duration
        else:
            syn_df[col_name] = syn_num[:, i]
    
    for i, col_idx in enumerate(info['cat_col_idx']):
        col_name = info['column_names'][col_idx]
        if col_idx == info['event_col_idx'] and apply_admin_censoring:
            event_values = syn_cat[:, i].copy()
            
            duration_col_name = info['column_names'][info['duration_col_idx']]
            raw_duration = np.exp(syn_num[:, [j for j, c in enumerate(info['num_col_idx']) if c == info['duration_col_idx']][0]])
            was_capped_high = raw_duration > max_observed_duration
            
            if np.any(was_capped_high):
                n_admin_censored = np.sum(was_capped_high)
                event_values[was_capped_high] = 0  
            
            syn_df[col_name] = event_values
        else:
            syn_df[col_name] = syn_cat[:, i]
    
    syn_df = syn_df[info['column_names']]
    
    return syn_df

def main():
    args = parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    diffusion, train_data, info = load_pretrained_model(args.model_path, args.dataset, device)
    
    synthetic_data = sample_data(diffusion, args.num_samples, args.batch_size, device)
    
    syn_df = convert_to_dataframe(synthetic_data, args.dataset, info, apply_admin_censoring=args.administrativecensoring)
    
    # Save to CSV
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    syn_df.to_csv(output_path, index=False)
    
    print(f"Saved {len(syn_df)} synthetic samples to {output_path}")

if __name__ == "__main__":
    main()
