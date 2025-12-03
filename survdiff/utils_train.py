"""
modified from https://github.com/MinkaiXu/TabDiff/tree/main
"""


import numpy as np
import pandas as pd
import os

from torch.utils.data import Dataset

import torch

import util


class TabularDataset(Dataset):
    def __init__(self, X_num, X_cat):
        self.X_num = X_num
        self.X_cat = X_cat

    def __getitem__(self, index):
        this_num = self.X_num[index]
        this_cat = self.X_cat[index]

        sample = (this_num, this_cat)

        return sample

    def __len__(self):
        return self.X_num.shape[0]
    

class TabDiffDataset(Dataset):
    def __init__(
            self,
            dataname,
            data_dir,
            info,
            isTrain=True,
            dequant_dist='none',
            int_dequant_factor=0.0,
    ):
        self.dataname = dataname
        self.data_dir = data_dir
        self.info = info
        self.isTrain = isTrain

        X_num, X_cat, categories, d_numerical, num_inverse, int_inverse, cat_inverse = preprocess_generic(
            data_dir, info, dequant_dist, int_dequant_factor, inverse=True
        )
        categories = np.array(categories)

        X_train_num, X_test_num = X_num
        X_train_cat, X_test_cat = X_cat

        X_train_num = torch.tensor(X_train_num).float()
        X_test_num = torch.tensor(X_test_num).float()
        X_train_cat = torch.tensor(X_train_cat)
        X_test_cat = torch.tensor(X_test_cat)

        self.X = torch.cat((X_train_num, X_train_cat), dim=1) if isTrain else torch.cat((X_test_num, X_test_cat), dim=1)
        
        self.num_inverse = num_inverse
        self.cat_inverse = cat_inverse
        self.int_inverse = int_inverse
        self.d_numerical = d_numerical
        self.categories = categories

    def __getitem__(self, index):
        return self.X[index]
    
    def __len__(self):
        return self.X.shape[0]


class SurvDiffDataset(Dataset):
    def __init__(
            self,
            dataname,
            data_dir,
            info,
            isTrain=True,
            dequant_dist='none',
            int_dequant_factor=0.0,
    ):
        self.dataname = dataname
        self.data_dir = data_dir
        self.info = info
        self.isTrain = isTrain

        X_num, X_cat, categories, d_numerical, num_inverse, int_inverse, cat_inverse = preprocess_survival(
            data_dir, info, dequant_dist, int_dequant_factor, inverse=True
        )
        categories = np.array(categories)

        X_train_num, X_test_num = X_num
        X_train_cat, X_test_cat = X_cat

        X_train_num = torch.tensor(X_train_num).float()
        X_test_num = torch.tensor(X_test_num).float()
        X_train_cat = torch.tensor(X_train_cat)
        X_test_cat = torch.tensor(X_test_cat)

        self.X = torch.cat((X_train_num, X_train_cat), dim=1) if isTrain else torch.cat((X_test_num, X_test_cat), dim=1)
        
        self.num_inverse = num_inverse
        self.cat_inverse = cat_inverse
        self.int_inverse = int_inverse
        self.d_numerical = d_numerical
        self.categories = categories
        
        self.duration_idx = 0 
        self.event_idx = 0    

    def __getitem__(self, index):
        return self.X[index]
    
    def __len__(self):
        return self.X.shape[0]
    
    def get_survival_indices(self):
        return {
            'duration_idx': self.duration_idx, 
            'event_idx': self.d_numerical + self.event_idx  
        }


def read_data(data_path: str, split: str):
    dataset_name = os.path.basename(data_path)
    
    csv_files = {
        'train': os.path.join(data_path, f'{dataset_name}.data.csv'),
        'test': os.path.join(data_path, f'{dataset_name}.test.csv')
    }
    
    if split in csv_files and os.path.exists(csv_files[split]):
        df = pd.read_csv(csv_files[split])
        return df.values
    
    # If CSV doesn't exist, reconstruct from numpy files
    X_num, X_cat, y = util.read_pure_data(data_path, split)
    
    info_path = os.path.join(data_path, 'info.json')
    if os.path.exists(info_path):
        info = util.load_json(info_path)
        
        n_total = len(info['column_names'])
        reconstructed = np.zeros((X_num.shape[0] if X_num is not None else X_cat.shape[0], n_total))
        
        if X_num is not None:
            reconstructed[:, info['num_col_idx']] = X_num
        if X_cat is not None:
            reconstructed[:, info['cat_col_idx']] = X_cat
        if y is not None:
            reconstructed[:, info['event_col_idx']] = y[:, 0] if y.ndim > 1 else y
            if y.ndim > 1 and y.shape[1] > 1:
                reconstructed[:, info['duration_col_idx']] = y[:, 1]
        
        return reconstructed
    
    data_parts = []
    if X_num is not None:
        data_parts.append(X_num)
    if X_cat is not None:
        data_parts.append(X_cat)
    if y is not None:
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        data_parts.append(y)
    
    if len(data_parts) == 0:
        raise ValueError(f"No data found for split '{split}'")
    elif len(data_parts) == 1:
        return data_parts[0]
    else:
        return np.column_stack(data_parts)


def preprocess_generic(dataset_path, info, dequant_dist='none', int_dequant_factor=0.0, inverse=False):

    T_dict = {
        'normalization': 'quantile',
        'num_nan_policy': 'mean',
        'cat_nan_policy': None,
        'cat_min_frequency': None,
        'cat_encoding': None,
        'y_policy': 'default', 
        'dequant_dist': dequant_dist,
        'int_dequant_factor': int_dequant_factor
    }

    T = util.Transformations(**T_dict)

    dataset = make_generic_dataset(dataset_path, T, info)

    X_num = dataset.X_num
    X_cat = dataset.X_cat

    X_train_num, X_test_num = X_num['train'], X_num['test']
    X_train_cat, X_test_cat = X_cat['train'], X_cat['test']

    categories = util.get_categories(X_train_cat)
    d_numerical = X_train_num.shape[1]

    X_num = (X_train_num, X_test_num)
    X_cat = (X_train_cat, X_test_cat)

    if inverse:
        num_inverse = dataset.num_transform.inverse_transform if dataset.num_transform is not None else lambda x: x
        int_inverse = dataset.int_transform.inverse_transform if dataset.int_transform is not None else lambda x: x
        cat_inverse = dataset.cat_transform.inverse_transform if dataset.cat_transform is not None else lambda x: x

        return X_num, X_cat, categories, d_numerical, num_inverse, int_inverse, cat_inverse
    else:
        return X_num, X_cat, categories, d_numerical


def preprocess_survival(dataset_path, info, dequant_dist='none', int_dequant_factor=0.0, inverse=False):

    T_dict = {
        'normalization': 'standard',
        'num_nan_policy': 'mean',
        'cat_nan_policy': None,
        'cat_min_frequency': None,
        'cat_encoding': None,
        'y_policy': 'default', 
        'dequant_dist': dequant_dist,
        'int_dequant_factor': int_dequant_factor
    }

    T = util.Transformations(**T_dict)
    dataset = make_survival_dataset(dataset_path, T, info)

    X_num = dataset.X_num
    X_cat = dataset.X_cat

    X_train_num, X_test_num = X_num['train'], X_num['test']
    X_train_cat, X_test_cat = X_cat['train'], X_cat['test']

    categories = util.get_categories(X_train_cat)
    d_numerical = X_train_num.shape[1]

    X_num = (X_train_num, X_test_num)
    X_cat = (X_train_cat, X_test_cat)

    if inverse:
        num_inverse = dataset.num_transform.inverse_transform if dataset.num_transform is not None else lambda x: x
        int_inverse = dataset.int_transform.inverse_transform if dataset.int_transform is not None else lambda x: x
        cat_inverse = dataset.cat_transform.inverse_transform if dataset.cat_transform is not None else lambda x: x

        return X_num, X_cat, categories, d_numerical, num_inverse, int_inverse, cat_inverse
    else:
        return X_num, X_cat, categories, d_numerical


def make_generic_dataset(data_path: str, T: util.Transformations, info):
    X_num = {}
    X_cat = {}

    num_col_idx = info['num_col_idx']  
    cat_col_idx = info['cat_col_idx']  

    for split in ['train', 'test']:
        full_data = read_data(data_path, split)

        num_features = full_data[:, num_col_idx] if len(num_col_idx) > 0 else np.empty((full_data.shape[0], 0))
        cat_features = full_data[:, cat_col_idx] if len(cat_col_idx) > 0 else np.empty((full_data.shape[0], 0))

        X_num[split] = num_features
        X_cat[split] = cat_features

    int_col_idx_wrt_num = info.get('int_col_idx_wrt_num', [])

    D = util.Dataset(
        X_num,
        X_cat, 
        {'train': np.zeros(X_num['train'].shape[0]), 'test': np.zeros(X_num['test'].shape[0])}, 
        int_col_idx_wrt_num,
        y_info={},
        task_type=util.TaskType('regression'),  # Use generic task type
        n_classes=None,
    )
    
    return util.transform_dataset(D, T, None)


def make_survival_dataset(data_path: str, T: util.Transformations, info):
    X_num = {}
    X_cat = {}

    num_col_idx = info['num_col_idx']  
    cat_col_idx = info['cat_col_idx'] 

    for split in ['train', 'test']:
        full_data = read_data(data_path, split)

        num_features = full_data[:, num_col_idx] if len(num_col_idx) > 0 else np.empty((full_data.shape[0], 0))
        cat_features = full_data[:, cat_col_idx] if len(cat_col_idx) > 0 else np.empty((full_data.shape[0], 0))

        if len(num_col_idx) > 0:
            duration_pos = num_col_idx.index(info['duration_col_idx'])
            num_features[:, duration_pos] = np.log(num_features[:, duration_pos] + 1e-8)

        X_num[split] = num_features
        X_cat[split] = cat_features

    int_col_idx_wrt_num = info.get('int_col_idx_wrt_num', [])

    D = util.Dataset(
        X_num,
        X_cat, 
        {'train': np.zeros(X_num['train'].shape[0]), 'test': np.zeros(X_num['test'].shape[0])},
        int_col_idx_wrt_num,
        y_info={},
        task_type=util.TaskType('survival'), 
        n_classes=None,
    )
    
    return util.transform_dataset(D, T, None)


def extract_survival_data(generated_data, d_numerical):

    num_data = generated_data[:, :d_numerical]
    cat_data = generated_data[:, d_numerical:]
    
    log_duration = num_data[:, 0] 
    event = cat_data[:, 0]        
    
    other_num = num_data[:, 1:]   
    other_cat = cat_data[:, 1:]  
    
    duration = torch.exp(log_duration)
    
    return {
        'duration': duration,
        'log_duration': log_duration,
        'event': event,
        'other_numerical': other_num,
        'other_categorical': other_cat
    }


def prepare_survival_for_cox(generated_data, d_numerical):

    survival_data = extract_survival_data(generated_data, d_numerical)
    
    duration_np = survival_data['duration'].detach().cpu().numpy()
    event_np = survival_data['event'].detach().cpu().numpy().astype(bool)
    
    return duration_np, event_np


def preprocess(dataset_path, y_only=False, dequant_dist='none', int_dequant_factor=0.0, task_type='survival', inverse=False, cat_encoding=None, concat=True):
    info = util.load_json(os.path.join(dataset_path, 'info.json'))
    return preprocess_survival(dataset_path, info, dequant_dist, int_dequant_factor, inverse)


def update_ema(target_params, source_params, rate=0.999):
    for target, source in zip(target_params, source_params):
        target.detach().mul_(rate).add_(source.detach(), alpha=1 - rate)



def concat_y_to_X(X, y):
    if X is None:
        return y.reshape(-1, 1)
    return np.concatenate([y.reshape(-1, 1), X], axis=1)


def make_dataset(data_path: str, T: util.Transformations, task_type='survival', change_val=False, concat=True, y_only=False):
    info = util.load_json(os.path.join(data_path, 'info.json'))
    return make_survival_dataset(data_path, T, info)