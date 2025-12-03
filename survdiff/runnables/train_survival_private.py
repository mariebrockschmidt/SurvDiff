import torch
import numpy as np
import json
import random
import wandb
import pickle
import argparse
import yaml
import sys
import os
import time
from datetime import datetime
from pathlib import Path
from torch.utils.data import DataLoader

# Add parent directory to Python path to import from survdiff modules
sys.path.append(str(Path(__file__).parent.parent))

from utils_train import SurvDiffDataset
from models.unified_ctime_diffusion import UnifiedCtimeDiffusion
from modules.main_modules import Model, UniModMLP
from modules.privacy_main_modules import PrivacyUniModMLP, PrivacyModel
from private_trainer_survival import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train privacy-preserving SurvDiff model")
    parser.add_argument("--config", type=str, default="config/default.yaml",
                       help="Config file path")
    parser.add_argument("--dataset", type=str, required=True,
                       help="Dataset name (should match folder in data/)")
    parser.add_argument("--exp_name", type=str, default="private_survdiff",
                       help="Experiment name for saving models and logs")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--wandb", action="store_true",
                       help="Enable Weights & Biases logging")
    
    # Survival-specific arguments
    parser.add_argument("--reduce_loss_cox", action="store_true", 
                       help="Reduce Cox loss for patients with durations in last 20%% of max duration")
    parser.add_argument("--cox_reduction_threshold", type=float, default=0.8,
                       help="Duration percentile threshold for Cox loss reduction (default: 0.8 = 80th percentile)")
    
    # Privacy arguments
    parser.add_argument("--no_privacy", action="store_true", default=False,
                       help="Disable differential privacy (privacy enabled by default)")
    parser.add_argument("--use_privacy", action="store_true", default=False,
                       help="Enable differential privacy (enabled by default unless --no_privacy is used)")
    parser.add_argument("--target_epsilon", type=float, default=1.0,
                       help="Target privacy budget epsilon (default: 1.0)")
    parser.add_argument("--target_delta", type=float, default=1e-5,
                       help="Target privacy budget delta (default: 1e-5)")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                       help="Maximum gradient norm for clipping (default: 1.0)")
    parser.add_argument("--noise_multiplier", type=float, default=None,
                       help="Noise multiplier (calculated automatically if not provided)")
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_config(config_path):
    """Load configuration file."""
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg


def setup_wandb(args, cfg):
    """Setup Weights & Biases logging."""
    if args.wandb:
        project_name = f"private_survdiff_{args.dataset}"
        wandb.init(
            project=project_name,
            name=args.exp_name,
            config={
                **cfg,
                'dataset': args.dataset,
                'seed': args.seed,
                'privacy': {
                    'use_privacy': args.use_privacy,
                    'target_epsilon': args.target_epsilon,
                    'target_delta': args.target_delta,
                    'max_grad_norm': args.max_grad_norm,
                    'noise_multiplier': args.noise_multiplier,
                }
            }
        )
        return wandb
    return None


def format_runtime(start_time, end_time):

    duration_seconds = end_time - start_time
    
    hours = int(duration_seconds // 3600)
    minutes = int((duration_seconds % 3600) // 60)
    seconds = int(duration_seconds % 60)
    milliseconds = int((duration_seconds % 1) * 1000)
    
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def log_training_completion(config_file, dataset, start_datetime, start_time, model_save_path, privacy_params):

    end_time = time.time()
    runtime_seconds = end_time - start_time
    runtime_formatted = format_runtime(start_time, end_time)
    
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    log_file = logs_dir / f"private_training_log_{dataset}.txt"
    
    if not log_file.exists():
        with open(log_file, 'w') as f:
            f.write("Config File\tDataset\tStart DateTime\tRuntime (HH:MM:SS.mmm)\tEpsilon\tDelta\tGrad Norm\tCheckpoint Folder\n")
    
    with open(log_file, 'a') as f:
        epsilon = privacy_params.get('target_epsilon', 'N/A')
        delta = privacy_params.get('target_delta', 'N/A')
        grad_norm = privacy_params.get('max_grad_norm', 'N/A')
        f.write(f"{config_file}\t{dataset}\t{start_datetime}\t{runtime_formatted}\t{epsilon}\t{delta}\t{grad_norm}\t{model_save_path}\n")
    
    print(f"Private training logged to: {log_file}")
    print(f"Total runtime: {runtime_formatted} ({runtime_seconds:.0f} seconds)")


def main():
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    args = parse_args()
    
    set_seed(args.seed)
    
    cfg = load_config(args.config)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    logger = setup_wandb(args, cfg)
    
    save_dir = Path('outputs') / args.exp_name
    model_save_path = save_dir / 'models'
    model_save_path.mkdir(parents=True, exist_ok=True)
    
    dataset = args.dataset
    data_dir = f"data/{dataset}"
    info_path = f"data/{dataset}/info.json"
    
    if not os.path.exists(info_path):
        raise FileNotFoundError(f"Dataset info not found: {info_path}")
    
    with open(info_path, 'r') as f:
        info = json.load(f)
    
    
    if 'event_col_idx' not in info or 'duration_col_idx' not in info:
        raise ValueError(
            f"Dataset {dataset} missing survival columns (event_col_idx, duration_col_idx). "
            "This script is for survival datasets only."
        )
    
    train_data = SurvDiffDataset(
        dataset, data_dir, info, 
        isTrain=True, 
        dequant_dist=cfg['data']['dequant_dist'], 
        int_dequant_factor=cfg['data']['int_dequant_factor']
    )
    
    train_loader = DataLoader(
        train_data,
        batch_size=cfg['train']['main']['batch_size'],
        shuffle=True,
        num_workers=0,  # Set to 0 for privacy (Opacus requirement)
        pin_memory=False
    )
    
    # Get dataset structure
    d_numerical, categories = train_data.d_numerical, train_data.categories
    
    if args.use_privacy:
        backbone = PrivacyUniModMLP(
            d_numerical=d_numerical,
            categories=categories,
            survival_head=True,  # ENABLED for survival analysis
            **cfg['unimodmlp_params']
        )
        model = PrivacyModel(
            denoise_fn=backbone, 
            **cfg['diffusion_params']['edm_params']
        )
    else:
        backbone = UniModMLP(
            d_numerical=d_numerical,
            categories=categories,
            survival_head=True,  # ENABLED for survival analysis
            **cfg['unimodmlp_params']
        )
        model = Model(
            backbone, 
            noise_dist='log_norm',  # Use log_norm for CTIME diffusion
            noise_dist_params=cfg['diffusion_params']['noise_dist_params'],
            noise_schedule_params=cfg['diffusion_params']['noise_schedule_params'],
            sampler_params=cfg['diffusion_params']['sampler_params'],
            **cfg['diffusion_params']['edm_params']
        )
    model.to(device)

    survival_config = {
        'use_survival': True,
        'duration_pos': info['num_col_idx'].index(info['duration_col_idx']),  # Position in numerical features
        'event_pos': info['cat_col_idx'].index(info['event_col_idx']),        # Position in categorical features
        
        'adaptive_weighting': cfg.get('survival', {}).get('adaptive_weighting', True),
        'target_cox_ratio': cfg.get('survival', {}).get('target_cox_ratio', 0.2),
        'ema_momentum': cfg.get('survival', {}).get('ema_momentum', 0.99),
        'max_cox_lambda': cfg.get('survival', {}).get('max_cox_lambda', 0.01),
        
        'lambda_calibration': cfg.get('survival', {}).get('lambda_calibration', 0.0),
        'target_event_mean': cfg.get('survival', {}).get('target_event_mean', 105.0),
        
        'reduce_cox_loss_long_durations': args.reduce_loss_cox,
        'cox_reduction_threshold': args.cox_reduction_threshold,  # Use command-line value
        'cox_reduction_alpha': cfg.get('survival', {}).get('cox_reduction_alpha', 0.1),  # Decay rate from YAML
    }
    
    
    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,  # No classifier-free guidance
        survival_config=survival_config,  # ENABLED with adaptive weighting
        noise_dist='log_norm',  # Use log_norm for CTIME diffusion
        edm_params=cfg['diffusion_params']['edm_params'],
        noise_dist_params=cfg['diffusion_params']['noise_dist_params'],
        noise_schedule_params=cfg['diffusion_params']['noise_schedule_params'],
        sampler_params=cfg['diffusion_params']['sampler_params'],
        device=device,
    )
    
    num_params = sum(p.numel() for p in diffusion.parameters())
    print(f"Model parameters: {num_params:,}")
    diffusion.to(device)
    
    use_privacy = not args.no_privacy  # Privacy enabled by default unless --no_privacy is used
    privacy_config = {
        'use_privacy': use_privacy,
        'target_epsilon': args.target_epsilon,
        'target_delta': args.target_delta,
        'max_grad_norm': args.max_grad_norm,
        'noise_multiplier': args.noise_multiplier,
    }
    
    trainer = Trainer(
        diffusion,
        train_loader,
        train_data,
        None,  
        None, 
        logger,
        **cfg['train']['main'],
        cox_warmup_epochs=cfg.get('survival', {}).get('cox_warmup_epochs', 0),
        model_save_path=str(model_save_path),
        device=device,
        ckpt_path=args.resume,
        exp_name=args.exp_name,
        **privacy_config  # Add privacy parameters
    )
    
    with open(model_save_path / 'config.pkl', 'wb') as f:
        pickle.dump(cfg, f)
    
    clean_info = info.copy()
    clean_info['data_path'] = f"data/{dataset}/{dataset}.data.csv"
    clean_info['test_path'] = f"data/{dataset}/{dataset}.test.csv"
    
    with open(model_save_path / 'info.json', 'w') as f:
        json.dump(clean_info, f, indent=2)
    with open(model_save_path / 'survival_config.json', 'w') as f:
        json.dump(survival_config, f, indent=2)
    with open(model_save_path / 'privacy_config.json', 'w') as f:
        json.dump(privacy_config, f, indent=2)
    
    
    if args.use_privacy:
        print(f"Privacy budget: ε = {args.target_epsilon}, δ = {args.target_delta}")
        print(f"Gradient clipping: {args.max_grad_norm}")
    print("=" * 80)
    
    trainer.run_loop()
    
    print(f"Model saved to: {model_save_path}")

    
    # Log training completion
    log_training_completion(args.config, args.dataset, start_datetime, start_time, model_save_path, privacy_config)
    
    # Clean up
    if logger:
        wandb.finish()
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()