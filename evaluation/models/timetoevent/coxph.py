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

class CoxPHTimeToEvent():
    def __init__(
            self,
            model_search_n_iter: Optional[int] = None,
            **kwargs: Any
    ):
        self.model = CoxPHFitter(**kwargs)

    def fit(self, X: pd.DataFrame, T: pd.Series, Y: pd.Series):
        self.fit_censoring_model(X, T, Y)

        df = X.copy()
        df["event"] = Y
        df["time"] = T

        self.model.fit(df, "time", "event")

        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        
        surv_f = self.model.predict_survival_function(X)

        return pd.Series(trapezoid(surv_f.values.T, surv_f.index), index=surv_f.T.index)
    

    def predict_any(self, X: pd.DataFrame, E: pd.Series) -> pd.Series:

            result = pd.Series([0.0]*len(X), index = E.index)

            if (E == 1).sum() > 0:
                result[E == 1] = self.predict(X[E == 1])
            if (E == 0).sum() > 0:
                result[E == 0] = self.predict_censoring(X[E == 0])
            
            return result
        
    def fit_censoring_model(self, X: pd.DataFrame, T: pd.Series, E: pd.Series) -> Any:

        xgb_params = {
            "n_jobs": 2,
            "verbosity": 0,
            "depth": 5,
            "random_state": 0,
        }

        self.tte_regressor = XGBRegressor(**xgb_params).fit(X[E == 0], T[E == 0])

        return self
        
    def predict_censoring(self, X: pd.DataFrame) -> Any:
        return self.tte_regressor.predict(X)

    def name(self) -> str:
            return "coxph"
