import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sksurv.datasets import (
    load_aids as load_aids_sksurv, 
    load_gbsg2 as load_gbsg2_sksurv,
)

try:
    from pycox import datasets as pycox_datasets
    PYCOX_AVAILABLE = True
except ImportError:
    PYCOX_AVAILABLE = False
    print("Warning: pycox not available. METABRIC dataset will not be available.")

NUM_KINDS = set("iu") | {"f"} 


def load_aids() -> pd.DataFrame:
    X, Y = load_aids_sksurv()
    Y_unp = np.array(Y, dtype=[("event", "int"), ("duration", "float")])
    df = X.copy()
    df["event"] = Y_unp["event"]
    df["duration"] = Y_unp["duration"]
    return df

def load_gbsg2() -> pd.DataFrame:
    X, Y = load_gbsg2_sksurv()
    Y_unp = np.array(Y, dtype=[("event", "int"), ("duration", "float")])
    df = X.copy()
    df["event"] = Y_unp["event"]
    df["duration"] = Y_unp["duration"]
    return df

def load_metabric() -> pd.DataFrame:
    if not PYCOX_AVAILABLE:
        raise ImportError("pycox is required to load METABRIC dataset. Please install pycox.")
    return pycox_datasets.metabric.read_df()


def load_from_csv(csv_path: str, target_cols: List[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for col in target_cols:
        if col not in df.columns:
            raise ValueError(f"Target column '{col}' not found in CSV.")
    return df



def infer_column_types(df: pd.DataFrame, target_cols: List[str]) -> Tuple[List[int], List[int], Dict[str, str]]:
    
    num_idx, cat_idx = [], []
    column_info = {}
    colnames = list(df.columns)
    
    known_numeric_cols = {"age", "duration", "time", "size", "psa", "tumor size", 
                         "time to treatment", "survival months", "tumor"}

    for j, col in enumerate(colnames):
        kind = df[col].dtype.kind
        col_lower = col.lower().strip()
        
        if col == "duration":
            num_idx.append(j)
            column_info[col] = "float"
        elif col == "event":
            cat_idx.append(j)
            column_info[col] = "str"  
        elif col_lower in known_numeric_cols or "age" in col_lower or "time" in col_lower or "size" in col_lower:
            num_idx.append(j)
            column_info[col] = "float"
            print(f"✓ Treating '{col}' as numeric (matched known pattern)")
        elif kind in NUM_KINDS:
            unique_vals = df[col].dropna().unique()
            is_pseudo_categorical = (
                len(unique_vals) <= 10 and  
                all(val == int(val) for val in unique_vals if pd.notna(val))  
            )
            
            if is_pseudo_categorical and col_lower not in known_numeric_cols:
                cat_idx.append(j)
                column_info[col] = "str"  # Treat as categorical
                print(f"🔄 Detected pseudo-categorical feature '{col}': {len(unique_vals)} unique values")
            else:
                num_idx.append(j)
                column_info[col] = "float"
        else:
            # Try to convert to numeric if it's a string column
            try:
                numeric_vals = pd.to_numeric(df[col], errors='coerce')
                non_null_count = numeric_vals.notna().sum()
                total_count = df[col].notna().sum()
                
                # If >80% can be converted to numeric, treat as numeric
                if total_count > 0 and non_null_count / total_count > 0.8:
                    num_idx.append(j)
                    column_info[col] = "float"
                    print(f"✓ Converting '{col}' to numeric ({non_null_count}/{total_count} values parseable)")
                else:
                    cat_idx.append(j)
                    column_info[col] = "str"
            except:
                cat_idx.append(j)
                column_info[col] = "str"

    return num_idx, cat_idx, column_info


def encode_categoricals(df: pd.DataFrame, skip_cols: List[str]) -> pd.DataFrame:
   
    df_encoded = df.copy()
    
    known_numeric_cols = {"age", "duration", "time", "size", "psa", "tumor size", 
                         "time to treatment", "survival months", "tumor"}
    
    for col in df_encoded.columns:
        if col in skip_cols:
            continue
        
        col_lower = col.lower().strip()
        
        if (col_lower in known_numeric_cols or "age" in col_lower or 
            "time" in col_lower or "size" in col_lower):
            if df_encoded[col].dtype == 'object' or df_encoded[col].dtype.name == 'category':
                try:
                    df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce')
                    print(f"✓ Converted '{col}' from string to numeric")
                except Exception:
                    pass 
        
        if df_encoded[col].dtype.name in ["object", "category"]:
            if df_encoded[col].dtype.name == "category":
                df_encoded[col] = df_encoded[col].astype('object')
            
            df_encoded[col] = df_encoded[col].fillna("").astype(str)
            df_encoded[col] = LabelEncoder().fit_transform(df_encoded[col])

    return df_encoded


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns with constant values."""
    return df.loc[:, df.nunique(dropna=False) > 1]


def clean_survival_data(df: pd.DataFrame, duration_col: str = "duration") -> pd.DataFrame:
    df_clean = df[df[duration_col] > 0].copy()
    df_clean = drop_constant_columns(df_clean)
    return df_clean


def prepare_survival_dataset(
    dataset_name: str,
    csv_path: Optional[str] = None,
    output_root: str = "data",
    test_size: float = 0.333,
    random_state: int = 42,
    event_col: str = "event",
    duration_col: str = "duration"
) -> Dict:
    
    # Load raw dataset
    dataset_name = dataset_name.lower()
    target_cols = [event_col, duration_col]
    
    if dataset_name == "aids":
        df_raw = load_aids()
        name = "aids"
    elif dataset_name == "gbsg2":
        df_raw = load_gbsg2()
        name = "gbsg2"
    elif dataset_name in ("metabric", "metabric_clinical"):
        df_raw = load_metabric()
        name = "metabric"
    elif dataset_name == "custom":
        if csv_path is None:
            raise ValueError("csv_path must be provided for custom dataset")
        df_raw = load_from_csv(csv_path, target_cols)
        name = Path(csv_path).stem
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Use: aids, gbsg2, metabric, support, flchain, whas500, leukemia, meningioma, or custom")

    print(f"Loaded {name} dataset: {len(df_raw)} samples, {len(df_raw.columns)} columns")
    
    df_clean = clean_survival_data(df_raw, duration_col)
    print(f"After cleaning: {len(df_clean)} samples, {len(df_clean.columns)} columns")
    
    num_idx, cat_idx, column_info = infer_column_types(df_clean, target_cols)
    print(f"Found {len(num_idx)} numerical and {len(cat_idx)} categorical features")
    
    df_encoded = encode_categoricals(df_clean, skip_cols=target_cols)
    
    df_encoded = df_encoded.fillna(0)
    
    df_encoded[event_col] = df_encoded[event_col].astype(int)
    df_encoded[duration_col] = df_encoded[duration_col].astype(float)
    
    project_root = Path(__file__).parent.parent  
    out_dir = project_root / output_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Split data
    df_train, df_test = train_test_split(
        df_encoded, 
        test_size=test_size, 
        random_state=random_state,
        stratify=None  
    )
    
    train_path = out_dir / f"{name}.data.csv"
    test_path = out_dir / f"{name}.test.csv"
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    
    print(f"Saved training data: {train_path} ({len(df_train)} samples)")
    print(f"Saved test data: {test_path} ({len(df_test)} samples)")
    
    colnames = list(df_encoded.columns)
    col_to_idx = {c: i for i, c in enumerate(colnames)}
    
    info = {
        "name": name,
        "header": None,
        "column_names": colnames,
        "num_col_idx": num_idx,
        "cat_col_idx": cat_idx,
        "event_col_idx": col_to_idx[event_col],
        "duration_col_idx": col_to_idx[duration_col],
        "file_type": "csv",
        "data_path": str(train_path.as_posix()),
        "val_path": None,
        "test_path": str(test_path.as_posix()),
        "column_info": column_info,
        "train_num": int(len(df_train)),
        "test_num": int(len(df_test)),
    }
    
    info_path = out_dir / "info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=4)
    
    print(f"Saved dataset info: {info_path}")
    
    return info



def main():
    parser = argparse.ArgumentParser(description="Prepare survival datasets for SurvDiff")
    parser.add_argument("--dataset", required=True, 
                       choices=["aids", "gbsg2", "metabric", "support", "flchain", "whas500", "leukemia", "meningioma", "ovariancancer", "prostate", "prostate2", "ovarian", "custom"],
                       help="Dataset to prepare")
    parser.add_argument("--csv", type=str, default=None,
                       help="Path to CSV file (required for custom dataset)")
    parser.add_argument("--output", type=str, default="data",
                       help="Output root directory (relative to project root)")
    parser.add_argument("--test_size", type=float, default=0.333,
                       help="Fraction of data for testing")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--event_col", type=str, default="event",
                       help="Name of event column")
    parser.add_argument("--duration_col", type=str, default="duration",
                       help="Name of duration column")
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.dataset == "custom" and args.csv is None:
        parser.error("--csv is required when --dataset is 'custom'")
    
    # Prepare dataset
    info = prepare_survival_dataset(
        dataset_name=args.dataset,
        csv_path=args.csv,
        output_root=args.output,
        test_size=args.test_size,
        random_state=args.seed,
        event_col=args.event_col,
        duration_col=args.duration_col
    )



if __name__ == "__main__":
    main()
