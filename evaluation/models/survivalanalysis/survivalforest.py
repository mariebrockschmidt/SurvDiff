from typing import Any, List

import numpy as np
import math
import pandas as pd
from sksurv.util import Surv
from sksurv.ensemble import RandomSurvivalForest

class SurvivalForestSurvivalAnalysis():
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
    ):
        self.model = RandomSurvivalForest(
            n_estimators=n_estimators, 
            max_depth=max_depth,
            )
        

    def fit(self, X: pd.DataFrame, T: pd.Series, Y: pd.Series):
        """Training logic"""
        y_struc = Surv.from_arrays(
            event=np.asarray(Y, dtype=bool),
            time=np.asarray(T, dtype=float),
        )

        self.model.fit(X, y_struc)

        self.feature_cols_ = X.columns.tolist()

        return self
    
    def predict(self, X: pd.DataFrame, time_horizons: List[float]) -> pd.DataFrame:
        """Predict event risk P(T <= t) at given horizons using sksurv RSF."""
        Xp = X.drop(columns=getattr(self, "constant_cols", []), errors="ignore")
        if hasattr(self, "feature_cols_"):
            Xp = Xp[self.feature_cols_]

        times = np.asarray(time_horizons, dtype=float)
        n_chunks = max(1, math.ceil(len(Xp) / 1024))

        preds_list = []
        for chunk in np.array_split(Xp, n_chunks):
            if len(chunk) == 0:
                continue
            surv_fns = self.model.predict_survival_function(chunk) 
            S = np.asarray([[fn(t) for t in times] for fn in surv_fns])  
            preds_list.append(1.0 - S)  
        preds = np.vstack(preds_list) if preds_list else np.empty((0, len(times)))

        return pd.DataFrame(preds, columns=time_horizons, index=Xp.index)

    
    def constant_columns(self, dataframe: pd.DataFrame) -> list:
        """
        Find constant value columns in a pandas dataframe.
        """
        return self.discrete_columns(dataframe, 1)
    
    def discrete_columns(self, dataframe: pd.DataFrame, max_classes: int = 10, return_counts: bool = False) -> list:
        """
        Find columns containing discrete values in a pandas dataframe.
        """
        return [
            (col, cnt) if return_counts else col
            for col, vals in dataframe.items()
            for cnt in [vals.nunique()]
            if cnt <= max_classes
        ]
    

    def name(self) -> str:
        return "survivalforest"