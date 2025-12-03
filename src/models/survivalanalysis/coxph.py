# from https://github.com/vanderschaarlab/synthcity
from typing import Any, List

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter


class CoxPHSurvivalAnalysis():
    def __init__(
        self,
        alpha: float = 0.05,
        fit_options: dict = {"step_size": 0.1},
        **kwargs: Any
    ):
        self.fit_options = fit_options
        self.model = CoxPHFitter(alpha=alpha, **kwargs)

    def fit(self, X: pd.DataFrame, T: pd.Series, Y: pd.Series):

        self.constant_cols = self.constant_columns(X)
        X = X.drop(columns=self.constant_cols)

        df = X.copy()
        df["event"] = Y
        df["time"] = T

        self.model.fit(df, "time", "event", fit_options=self.fit_options)

        return self

    def predict(self, X: pd.DataFrame, time_horizons: List) -> pd.DataFrame:
        "Predict risk estimation"

        X = X.drop(columns=self.constant_cols)

        chunks = int(len(X) / 1024) + 1

        preds_ = []
        for chunk in np.array_split(X, chunks):
            local_preds_ = np.zeros([len(chunk), len(time_horizons)])
            surv = self.model.predict_survival_function(chunk)
            surv_times = np.asarray(surv.index).astype(int)
            surv = np.asarray(surv.T)

            for t, eval_time in enumerate(time_horizons):
                tmp_time = np.where(eval_time <= surv_times)[0]
                if len(tmp_time) == 0:
                    local_preds_[:, t] = 1.0 - surv[:, 0]
                else:
                    local_preds_[:, t] = 1.0 - surv[:, tmp_time[0]]

            preds_.append(local_preds_)

        return pd.DataFrame(
            np.concatenate(preds_, axis=0), columns=time_horizons, index=X.index
        )
    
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
        return "cox_ph"
