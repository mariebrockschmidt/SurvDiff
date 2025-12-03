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

from utils_train import TabDiffDataset
from models.unified_ctime_diffusion import UnifiedCtimeDiffusion
from modules.main_modules import Model, UniModMLP
from trainer_tabdiff import TabDiffTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train TabDiff model")
    parser.add_argument("--config", type=str, default="config/default.yaml", 
                       help="Config file path")
    parser.add_argument("--dataset", type=str, required=True,
                       help="Dataset name (should match folder in data/)")
    parser.add_argument("--exp_name", type=str, default="tabdiff_benchmark",
                       help="Experiment name for saving models and logs")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--wandb", action="store_true",
                       help="Enable Weights & Biases logging")
    parser.add_argument("--loss_ibs", action="store_true",
                       help="Force enable IBS loss (overrides YAML config, no effect in TabDiff)")
    parser.add_argument("--reduce_loss_cox", action="store_true", 
                       help="Reduce Cox loss for long-duration patients (no effect in TabDiff)")
    parser.add_argument("--cox_reduction_threshold", type=float, default=0.8,
                       help="Duration percentile threshold for Cox loss reduction (no effect in TabDiff)")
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

    script_dir = Path(__file__).resolve().parent
    model_save_path = script_dir.parent / "ckpts" / f"{args.exp_name}_{dataset}"
    model_save_path.mkdir(parents=True, exist_ok=True)

    seed = args.seed
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    batch_size = cfg['train']['main']['batch_size']
    
    train_data = TabDiffDataset(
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
    
    d_numerical, categories = train_data.d_numerical, train_data.categories
    
    backbone = UniModMLP(
        d_numerical=d_numerical,
        categories=categories,
        survival_head=False,  
        **cfg['unimodmlp_params']
    )
    model = Model(backbone, **cfg['diffusion_params']['edm_params'])
    model.to(device)

    diffusion = UnifiedCtimeDiffusion(
        num_classes=categories,
        num_numerical_features=d_numerical,
        denoise_fn=model,
        y_only_model=None,  
        survival_config=None,  
        noise_dist='log_norm',  
        **cfg['diffusion_params'],
        device=device,
    )
    
    num_params = sum(p.numel() for p in diffusion.parameters())
    diffusion.to(device)

    # Initialize logging
    project_name = f"tabdiff_benchmark_{dataset}"
    wandb_mode = 'online' if args.wandb else 'disabled'
    logger = wandb.init(
        project=project_name, 
        name=args.exp_name,
        config=cfg,
        mode=wandb_mode,
    )

    trainer = TabDiffTrainer(
        diffusion,
        train_loader,
        train_data,
        None,  
        None, 
        logger,
        **cfg['train']['main'],
        model_save_path=str(model_save_path),
        device=device,
        ckpt_path=args.resume,
        exp_name=args.exp_name, 
    )

    with open(model_save_path / 'config.pkl', 'wb') as f:
        pickle.dump(cfg, f)
    
    # Create clean info with relative paths for cross-platform compatibility
    clean_info = info.copy()
    clean_info['data_path'] = f"data/{dataset}/{dataset}.data.csv"
    clean_info['test_path'] = f"data/{dataset}/{dataset}.test.csv"
    
    with open(model_save_path / 'info.json', 'w') as f:
        json.dump(clean_info, f, indent=2)
    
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
