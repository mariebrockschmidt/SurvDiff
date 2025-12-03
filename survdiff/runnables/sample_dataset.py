import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split


def load_existing_dataset(dataset_name: str, data_root: str = "data") -> Tuple[pd.DataFrame, Dict]:

    project_root = Path(__file__).parent.parent
    dataset_dir = project_root / data_root / dataset_name
    
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    
    info_path = dataset_dir / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Info file not found: {info_path}")
    
    with open(info_path, 'r') as f:
        info = json.load(f)

    train_file = dataset_dir / f"{dataset_name}.data.csv"
    test_file = dataset_dir / f"{dataset_name}.test.csv"
    
    if not train_file.exists():
        raise FileNotFoundError(f"Training file not found: {train_file}")
    if not test_file.exists():
        raise FileNotFoundError(f"Test file not found: {test_file}")
    
    df_train = pd.read_csv(train_file)
    df_test = pd.read_csv(test_file)
    
    df_combined = pd.concat([df_train, df_test], ignore_index=True)
    

    return df_combined, info


def sample_dataset(
    source_dataset: str,
    new_dataset_name: str,
    sample_size: int,
    output_root: str = "data",
    test_size: float = 0.333,
    random_state: int = 42,
    stratify_by_event: bool = True
) -> Dict:
    
    df_full, original_info = load_existing_dataset(source_dataset, output_root)
    
    if sample_size >= len(df_full):
        raise ValueError(f"Sample size {sample_size} must be smaller than dataset size {len(df_full)}")
    
    if sample_size < 10:
        raise ValueError(f"Sample size {sample_size} is too small. Minimum is 10 samples.")
    
    print(f"Sampling {sample_size} rows from {len(df_full)} total rows")
    
    np.random.seed(random_state)
    
    if stratify_by_event and 'event_col_idx' in original_info:
        event_col_idx = original_info['event_col_idx']
        event_col_name = original_info['column_names'][event_col_idx]
        
        try:
            df_sampled = df_full.groupby(event_col_name, group_keys=False).apply(
                lambda x: x.sample(min(len(x), max(1, int(sample_size * len(x) / len(df_full)))), 
                                 random_state=random_state)
            ).reset_index(drop=True)
            
            if len(df_sampled) != sample_size:
                if len(df_sampled) > sample_size:
                    df_sampled = df_sampled.sample(n=sample_size, random_state=random_state)
                else:
                    remaining_needed = sample_size - len(df_sampled)
                    remaining_indices = df_full.index.difference(df_sampled.index)
                    additional_samples = df_full.loc[remaining_indices].sample(
                        n=remaining_needed, random_state=random_state
                    )
                    df_sampled = pd.concat([df_sampled, additional_samples], ignore_index=True)
            
            print(f"Used stratified sampling by event column '{event_col_name}'")
            event_dist = df_sampled[event_col_name].value_counts().sort_index()
            print(f"   Event distribution: {dict(event_dist)}")
            
        except Exception as e:
            print(f"Stratified sampling failed ({e}), using random sampling instead")
            df_sampled = df_full.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    else:
        df_sampled = df_full.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
        print("Used random sampling")
    
    
    project_root = Path(__file__).parent.parent
    out_dir = project_root / output_root / new_dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df_train, df_test = train_test_split(
        df_sampled,
        test_size=test_size,
        random_state=random_state,
        stratify=df_sampled.iloc[:, original_info['event_col_idx']] if 'event_col_idx' in original_info else None
    )
    
    train_path = out_dir / f"{new_dataset_name}.data.csv"
    test_path = out_dir / f"{new_dataset_name}.test.csv"
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    
    new_info = original_info.copy()
    new_info.update({
        "name": new_dataset_name,
        "data_path": str(train_path.as_posix()),
        "test_path": str(test_path.as_posix()),
        "train_num": int(len(df_train)),
        "test_num": int(len(df_test)),
        "sampled_from": source_dataset,
        "original_size": len(df_full),
        "sample_size": sample_size,
        "sampling_seed": random_state,
    })
    
    info_path = out_dir / "info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(new_info, f, indent=4)
    
    
    return new_info


def list_available_datasets(data_root: str = "data") -> List[str]:
    project_root = Path(__file__).parent.parent
    data_dir = project_root / data_root
    
    if not data_dir.exists():
        return []
    
    datasets = []
    for item in data_dir.iterdir():
        if item.is_dir() and (item / "info.json").exists():
            datasets.append(item.name)
    
    return sorted(datasets)


def main():
    parser = argparse.ArgumentParser(
        description="Create smaller datasets by randomly sampling from existing datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("--source", type=str,
                       help="Source dataset name to sample from")
    parser.add_argument("--name", type=str,
                       help="Name for the new sampled dataset")
    parser.add_argument("--size", type=int,
                       help="Number of samples to include in the new dataset")
    parser.add_argument("--output", type=str, default="data",
                       help="Output root directory (default: data)")
    parser.add_argument("--test_size", type=float, default=0.333,
                       help="Fraction of sampled data for testing (default: 0.333)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--no_stratify", action="store_true",
                       help="Disable stratified sampling by event column")
    parser.add_argument("--list", action="store_true",
                       help="List all available datasets and exit")
    
    args = parser.parse_args()
    
    if args.list:
        datasets = list_available_datasets(args.output)
        if datasets:
            print("Available datasets to sample from:")
            for dataset in datasets:
                print(f"   - {dataset}")
        else:
            print("No datasets found. Run prepare_data.py first to create datasets.")
        return
    
    if not args.source:
        parser.error("--source is required (or use --list to see available datasets)")
    if not args.name:
        parser.error("--name is required")
    if not args.size:
        parser.error("--size is required")
    
    if args.size <= 0:
        parser.error("--size must be positive")
    if not (0.0 < args.test_size < 1.0):
        parser.error("--test_size must be between 0 and 1")
    
    available_datasets = list_available_datasets(args.output)
    if args.source not in available_datasets:
        print(f"Source dataset '{args.source}' not found.")
        if available_datasets:
            print("Available datasets:")
            for dataset in available_datasets:
                print(f"   - {dataset}")
        else:
            print("Run prepare_data.py first to create datasets.")
        return
    
    project_root = Path(__file__).parent.parent
    target_dir = project_root / args.output / args.name
    if target_dir.exists():
        response = input(f"Dataset '{args.name}' already exists. Overwrite? (y/N): ")
        if response.lower() != 'y':
            print("Aborted.")
            return
    
    
    try:
        info = sample_dataset(
            source_dataset=args.source,
            new_dataset_name=args.name,
            sample_size=args.size,
            output_root=args.output,
            test_size=args.test_size,
            random_state=args.seed,
            stratify_by_event=not args.no_stratify
        )
        
 
        
    except Exception as e:
        print(f"Error during sampling: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
