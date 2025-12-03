# stdlib
from typing import Any, List

# third party
import numpy as np
import pandas as pd
from lifelines import WeibullAFTFitter

class WeibullAFTSurvivalAnalysis():
    def __init__(self, **kwargs: Any) -> None:
        self.model = WeibullAFTFitter(**kwargs)

    def fit(self, X: pd.DataFrame, T: pd.Series, Y: pd.Series):

        df = X.copy()
        df["event"] = Y
        df["time"] = T

        self.model.fit(df, "time", "event")

        return self

    def predict(self, X: pd.DataFrame, time_horizons: List) -> pd.DataFrame:
        "Predict time-to-event"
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
    
    def name(self) -> str:
        return "survival_weibull_aft"

