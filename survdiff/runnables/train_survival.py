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

sys.path.append(str(Path(__file__).parent.parent))

from utils_train import SurvDiffDataset
from models.unified_ctime_diffusion import UnifiedCtimeDiffusion
from modules.main_modules import Model, UniModMLP
from trainer_survival import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train SurvDiff model")
    parser.add_argument("--config", type=str, default="config/efficient.yaml", 
                       help="Config file path (use efficient.yaml for adaptive weighting)")
    parser.add_argument("--dataset", type=str, required=True,
                       help="Dataset name (should match folder in data/)")
    parser.add_argument("--exp_name", type=str, default="survdiff_adaptive",
                       help="Experiment name for saving models and logs")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--wandb", action="store_true",
                       help="Enable Weights & Biases logging")
    parser.add_argument("--reduce_loss_cox", action="store_true", 
                       help="Reduce Surv loss for patients with durations in last 20%% of max duration")
    parser.add_argument("--cox_reduction_threshold", type=float, default=0.8,
                       help="Duration percentile threshold for Surv loss reduction (default: 0.8 = 80th percentile)")
    return parser.parse_args()


def main():
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    np.set_printoptions(suppress=True)
    torch.set_printoptions(sci_mode=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    dataset = args.dataset
    data_dir = f'data/{dataset}'
    info_path = f'data/{dataset}/info.json'
    
    if not Path(info_path).exists():
        raise FileNotFoundError(
            f"Dataset info not found: {info_path}\n"
            f"Run 'python prepare_data.py --dataset {dataset}' first"
        )
    
    with open(info_path, 'r') as f:
        info = json.load(f)
    print(f"Loaded dataset info for: {info['name']}")

    if 'event_col_idx' not in info or 'duration_col_idx' not in info:
        raise ValueError(
            f"Dataset {dataset} missing survival columns (event_col_idx, duration_col_idx). "
            "This script is for survival datasets only."
        )

    script_dir = Path(__file__).resolve().parent
    model_save_path = script_dir.parent / "ckpts" / f"{args.exp_name}_{dataset}"
    model_save_path.mkdir(parents=True, exist_ok=True)

    seed = args.seed
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    print(f"Set random seed: {seed}")

    batch_size = cfg['train']['main']['batch_size']
    
    train_data = SurvDiffDataset(
        dataset, data_dir, info, 
        isTrain=True, 
        dequant_dist=cfg['data']['dequant_dist'], 
        int_dequant_factor=cfg['data']['int_dequant_factor']
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    print(f"Training DataLoader: {len(train_loader)} batches, batch_size={batch_size}, samples={len(train_data)}")
    
    d_numerical, categories = train_data.d_numerical, train_data.categories
    print(f"Dataset structure: {d_numerical} numerical, {len(categories)} categorical features")
    
    backbone = UniModMLP(
        d_numerical=d_numerical,
        categories=categories,
        survival_head=True,  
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
        y_only_model=None, 
        survival_config=survival_config,  
        noise_dist='log_norm',  # Use log_norm for CTIME diffusion
        edm_params=cfg['diffusion_params']['edm_params'],
        noise_dist_params=cfg['diffusion_params']['noise_dist_params'],
        noise_schedule_params=cfg['diffusion_params']['noise_schedule_params'],
        sampler_params=cfg['diffusion_params']['sampler_params'],
        device=device,
    )
    
    num_params = sum(p.numel() for p in diffusion.parameters())
    diffusion.to(device)

    project_name = f"survdiff_{dataset}"
    wandb_mode = 'online' if args.wandb else 'disabled'

    if not args.wandb:
        os.environ["WANDB_MODE"] = "disabled"
        os.environ["WANDB_SILENT"] = "true"
    
    logger = wandb.init(
        project=project_name, 
        name=args.exp_name,
        config=cfg,
        mode=wandb_mode,
        settings=wandb.Settings(console="off" if not args.wandb else "auto")
    )
    print(f"Logging mode: {wandb_mode}")

    trainer = Trainer(
        diffusion,
        train_loader,
        train_data,
        None, 
        None,  
        logger,
        **cfg['train']['main'],
        cox_warmup_epochs=cfg.get('survival', {}).get('cox_warmup_epochs', 0),  # Add Cox warmup epochs
        model_save_path=str(model_save_path),
        device=device,
        ckpt_path=args.resume,
        exp_name=args.exp_name,  # Pass experiment name for plotting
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
    
    
    trainer.run_loop()
    
    print(f"Model saved to: {model_save_path}")

    
    log_training_completion(args.config, dataset, start_datetime, start_time, model_save_path)


def format_runtime(start_time, end_time):

    duration_seconds = end_time - start_time
    
    hours = int(duration_seconds // 3600)
    minutes = int((duration_seconds % 3600) // 60)
    seconds = int(duration_seconds % 60)
    milliseconds = int((duration_seconds % 1) * 1000)
    
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def log_training_completion(config_file, dataset, start_datetime, start_time, model_save_path):

    end_time = time.time()
    runtime_seconds = end_time - start_time
    runtime_formatted = format_runtime(start_time, end_time)
    
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    log_file = logs_dir / f"training_log_{dataset}.txt"
    
    if not log_file.exists():
        with open(log_file, 'w') as f:
            f.write("Config File\tDataset\tStart DateTime\tRuntime (HH:MM:SS.mmm)\tCheckpoint Folder\n")
    
    with open(log_file, 'a') as f:
        f.write(f"{config_file}\t{dataset}\t{start_datetime}\t{runtime_formatted}\t{model_save_path}\n")
    
    print(f"Total runtime: {runtime_formatted} ({runtime_seconds:.0f} seconds)")


if __name__ == "__main__":
    main()
