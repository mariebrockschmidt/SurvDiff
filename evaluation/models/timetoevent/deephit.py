import torch
import numpy as np
import torchtuples as tt
import matplotlib.pyplot as plt
import pandas as pd
from typing import Any, Optional

from sklearn.preprocessing import LabelEncoder
from pycox.models import DeepHitSingle
from lifelines import CoxPHFitter
from lifelines import KaplanMeierFitter
from xgboost import XGBClassifier, XGBRegressor 
from sksurv.datasets import load_aids
from sklearn.model_selection import train_test_split
from scipy.integrate import trapezoid

from utils.constants import DEVICE

class DeepHitTimeToEvent():
    def __init__(
            self,
            model_search_n_iter: Optional[int] = None,
            num_durations: int = 1000,
            batch_size: int = 100,
            epochs: int = 2000,
            lr: float = 1e-3,
            dim_hidden: int = 300,
            alpha: float = 0.28,
            sigma: float = 0.38,
            dropout: float = 0.02,
            patience: int = 20,
            batch_norm: bool = False,
            random_state: int = 42,         
    ):
        if model_search_n_iter is not None:
            epochs = model_search_n_iter
        self.num_durations = num_durations
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.dim_hidden = dim_hidden
        self.alpha = alpha
        self.sigma = sigma
        self.dropout = dropout
        self.patience = patience
        self.batch_norm = batch_norm
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, T: pd.Series, E: pd.Series):
        self.fit_censoring_model(X, T, E)

        labtrans = DeepHitSingle.label_transform(self.num_durations)

        X = np.asarray(X).astype("float32")
        T = np.asarray(T).astype(int)

        X_train, X_val, E_train, E_val, T_train, T_val = train_test_split(X, E, T, random_state=self.random_state)

        def get_target(df):
            return (np.asarray(df[0]), np.asarray(df[1]))

        y_train = labtrans.fit_transform(*get_target((T_train, E_train)))
        y_val = labtrans.transform(*get_target((T_val, E_val)))

        self.duration_index = labtrans.cuts

        in_features = X_train.shape[1]
        out_features = labtrans.out_features

        net = torch.nn.Sequential(
            torch.nn.Linear(in_features, self.dim_hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.dim_hidden, self.dim_hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.dim_hidden, self.dim_hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.dim_hidden, out_features),
        ).to(DEVICE)

        self.model = DeepHitSingle(
            net,
            tt.optim.Adam(),
            alpha = self.alpha,
            sigma=self.sigma,
            duration_index = self.duration_index,
        )
        self.model.optimizer.set_lr(self.lr)

        callbacks = [tt.callbacks.EarlyStopping(patience=self.patience)]

        self.model.fit(
            X_train,
            y_train,
            self.batch_size,
            self.epochs,
            callbacks,
            val_data=(X_val, y_val),
            verbose=True,
        )

        return self
    

    def predict(self, X: pd.DataFrame):

        self.model.net.eval()

        X_np = np.asarray(X).astype("float32")

        surv_f = self.model.predict_surv_df(X_np)

        return pd.Series(trapezoid(surv_f.T.values, surv_f.index.values), index=X.index)
    
    def predict_any(self, X: pd.DataFrame, E: pd.Series) -> pd.Series:

        result = pd.Series(np.zeros(len(X), dtype=np.float32), index = E.index)

        if (E == 1).sum() > 0:
            result[E == 1] = self.predict(X[E == 1])
        if (E == 0).sum() > 0:
            result[E == 0] = self.predict_censoring(X[E == 0])
        
        return result
    
    def fit_censoring_model(self, X: pd.DataFrame, T: pd.Series, E: pd.Series) -> Any:

        xgb_params = {
            "n_jobs" : 2,
            "verbosity" : 0,
            "depth" : 5,
            "random_state" : 42,
        }

        self.tte_regressor = XGBRegressor(**xgb_params).fit(X[E == 0], T[E == 0])

        return self
    
    def predict_censoring(self, X: pd.DataFrame) -> Any:
        return self.tte_regressor.predict(X)
    
    def name(self) -> str:
        return "deephit"


