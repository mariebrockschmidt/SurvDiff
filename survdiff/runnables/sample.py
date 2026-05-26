import torch
import numpy as np
import pandas as pd
import json
import argparse
from pathlib import Path
import pickle
import yaml

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils_train import SurvDiffDataset
from models.unified_ctime_diffusion import UnifiedCtimeDiffusion
from modules.main_modules import Model, UniModMLP

def parse_args():
    p = argparse.ArgumentParser(description="Sampling from trained SurvDiff model")
    p.add_argument("--model_path", type=str, required=True, help="Path to trained model checkpoint")
    p.add_argument("--config", type=str, default=None,
                   help="Path to config file used for training. Defaults to config.pkl next to the checkpoint.")
    p.add_argument("--dataset", type=str, required=True, help="Dataset name")
    p.add_argument("--num_samples", type=int, default=1000, help="Number of samples to generate")
    p.add_argument("--output_path", type=str, required=True, help="Output CSV file path (suggest: outputs/generated_data/filename.csv)")
    p.add_argument("--batch_size", type=int, default=1000, help="Batch size for sampling")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--administrativecensoring", action="store_true", 
                   help="Apply administrative censoring: cap survival times to study length and set events to censored for capped times")
    return p.parse_args()

def load_config(model_path, config_path=None):
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
    else:
        path = Path(model_path).resolve().parent / "config.pkl"
        if not path.exists():
            path = Path(__file__).resolve().parent.parent / "config" / "default.yaml"

    if path.suffix == ".pkl":
        with open(path, "rb") as f:
            config = pickle.load(f)
    else:
        with open(path, "r") as f:
            config = yaml.safe_load(f)

    print(f"Using config: {path}")
    return config

def load_pretrained_model(model_path, dataset, config, device):
    
    print(f"Loading pretrained model from {model_path}")
    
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
        print("Loading pretrained model from", model_path, "(survival format)")
    elif 'ema_model_state_dict' in checkpoint:
        denoise_state_dict = checkpoint['ema_model_state_dict']
        num_schedule_state_dict = checkpoint['ema_num_schedule_state_dict']
        cat_schedule_state_dict = None  
        print("Loading pretrained model from", model_path, "(TabDiff EMA format)")
    elif 'model_state_dict' in checkpoint:
        denoise_state_dict = checkpoint['model_state_dict']
        num_schedule_state_dict = None
        cat_schedule_state_dict = None
        print("Loading pretrained model from", model_path, "(TabDiff format)")
    else:
        raise ValueError(f"Unknown checkpoint format. Available keys: {list(checkpoint.keys())}")
    
    
    d_numerical, categories = train_data.d_numerical, train_data.categories
    unimodmlp_params = config['unimodmlp_params']
    
    backbone = UniModMLP(
        d_numerical=d_numerical,
        categories=categories,
        survival_head=False, 
        num_layers=unimodmlp_params['num_layers'],
        d_token=unimodmlp_params['d_token'],
        n_head=unimodmlp_params['n_head'],
        factor=unimodmlp_params['factor'],
        bias=unimodmlp_params['bias'],
        dim_t=unimodmlp_params['dim_t'],
        use_mlp=True
    )
    model = Model(
        backbone, 
        precond=config['diffusion_params']['edm_params']['precond'], 
        sigma_data=config['diffusion_params']['edm_params']['sigma_data'], 
        net_conditioning=config['diffusion_params']['edm_params']['net_conditioning']
    )
    
    
    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,
        survival_config={'use_survival': False},  
        num_timesteps=config['sampling']['num_steps'],
        scheduler='power_mean',
        sampler_params=config['diffusion_params']['sampler_params'],
        cat_scheduler='log_linear',
        noise_dist='log_norm',
        edm_params=config['diffusion_params']['edm_params'],
        noise_dist_params=config['diffusion_params']['noise_dist_params'],
        noise_schedule_params=config['diffusion_params']['noise_schedule_params'],
        device=device,
    )
    
    filtered_state_dict = {
        k: v for k, v in denoise_state_dict.items()
        if "survival_mlp" not in k
    }
    diffusion._denoise_fn.load_state_dict(filtered_state_dict, strict=True)
    
    if num_schedule_state_dict is not None:
        diffusion.num_schedule.load_state_dict(num_schedule_state_dict)
    if cat_schedule_state_dict is not None:
        diffusion.cat_schedule.load_state_dict(cat_schedule_state_dict)
    
    diffusion = diffusion.to(device)
    diffusion.eval()
    
    return diffusion, train_data, info

def sample_data(diffusion, num_samples, batch_size, device):
    
    diffusion.eval()
    
    print(f"Generating {num_samples} samples...")
    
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
    
    config = load_config(args.model_path, args.config)
    diffusion, train_data, info = load_pretrained_model(args.model_path, args.dataset, config, device)
    
    synthetic_data = sample_data(diffusion, args.num_samples, args.batch_size, device)
    
    syn_df = convert_to_dataframe(synthetic_data, args.dataset, info, apply_admin_censoring=args.administrativecensoring)
    
    # Save to CSV
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    syn_df.to_csv(output_path, index=False)
    
    print(f"Saved {len(syn_df)} synthetic samples to {output_path}")
    print("Sample statistics:")
    print(syn_df.describe())

if __name__ == "__main__":
    main()
