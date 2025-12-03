# stdlib
from typing import Any, List, Optional

# third party
import numpy as np
import pandas as pd
from pydantic import validate_arguments
from xgboost import XGBRegressor

from utils.constants import DEVICE
from models.survivalanalysis.deephit import DeephitSurvivalAnalysis


class TimeToEventPredictor():
    def __init__(
        self,
        time_points: int = 100,
        target_column: str = "event",
        tte_column: str = "duration",
        device: Any = DEVICE,
        **kwargs: Any
    ) -> None:
        super().__init__()

        self.model = DeephitSurvivalAnalysis()
        self.time_points = time_points
        self.target_column = target_column
        self.tte_column = tte_column


    def fit(self, X: pd.DataFrame, T: pd.Series, Y: pd.Series):
        self.model.fit(X, T, Y)

        self.time_horizons = np.linspace(
            T.min(), T.max(), self.time_points, dtype=int
        ).tolist()

        surv_fn = self.model.predict(X, time_horizons=self.time_horizons)
        surv_fn = surv_fn.loc[:, ~surv_fn.columns.duplicated()]

        data = X.copy()
        data[surv_fn.columns] = surv_fn
        data[self.target_column] = Y

        Tlog = np.log(T + 1e-8)

        xgb_params = {
            "n_jobs": 2,
            "n_estimators": 200,
            "verbosity": 0,
            "depth": 5,
            "random_state": 0,
        }

        self.tte_regressor = XGBRegressor(**xgb_params).fit(data, Tlog)

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        "Predict time-to-event"
        return self.predict_any(X, pd.Series([1] * len(X), index=X.index))

    def predict_any(self, X: pd.DataFrame, E: pd.Series) -> pd.Series:
        "Predict time-to-event or censoring"

        surv_fn = self.model.predict(X, time_horizons=self.time_horizons)
        surv_fn = surv_fn.loc[:, ~surv_fn.columns.duplicated()]

        data = X.copy()
        data[surv_fn.columns] = surv_fn
        data[self.target_column] = E

        return np.exp(self.tte_regressor.predict(data))

    def name() -> str:
        return "tte_predictor"
