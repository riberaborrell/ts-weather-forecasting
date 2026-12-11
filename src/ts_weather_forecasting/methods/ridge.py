"""Ridge regression: one linear model per lead time on the shared features."""

from typing import Self

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ts_weather_forecasting.core import LEADS, DataView
from ts_weather_forecasting.features import (
    HISTORY_HOURS,
    climatology_table,
    stacked_features,
    training_frame,
)

# Hand-picked: on five present times between 2008 and 2024, strengths from 0.1 to
# 1000 changed the MAE by at most 0.04 °C, since the training sets are large.
ALPHA = 10.0


def _inputs(features: pd.DataFrame) -> pd.DataFrame:
    # The lead is constant within each per-lead model, so it carries no information.
    return features.drop(columns="lead").astype(np.float64)


class RidgeRegression:
    """Direct multi-step forecast: a standardized ridge regression for each lead.

    Each of the 24 models predicts the temperature at `t0 + lead` from the features
    in `features.stacked_features` (lags, rolling statistics, calendar and
    climatology). The climatology table and the standardization are fitted on the
    training data only.
    """

    name = "ridge"

    def __init__(self, alpha: float = ALPHA) -> None:
        self.alpha = alpha
        self.climatology: np.ndarray | None = None
        self.models: dict[int, Pipeline] = {}

    def fit(self, view: DataView) -> Self:
        self.climatology = climatology_table(view.history["temperature_raw"])
        self.models = {}
        for lead in LEADS:
            features, target = training_frame(
                view.history, self.climatology, leads=[lead]
            )
            self.models[lead] = make_pipeline(
                StandardScaler(), Ridge(alpha=self.alpha)
            ).fit(_inputs(features), target)
        return self

    def predict(self, view: DataView) -> np.ndarray:
        # A long gap in the look-back would leave features missing; repeating the
        # last value before it keeps the forecast defined.
        temperature = view.history["temperature"].iloc[-HISTORY_HOURS:].ffill().bfill()
        features = _inputs(
            stacked_features(
                temperature,
                pd.DatetimeIndex([view.t0] * len(LEADS)),
                np.array(LEADS),
                self.climatology,
            )
        )
        return np.array(
            [
                self.models[lead].predict(features.iloc[[row]])[0]
                for row, lead in enumerate(LEADS)
            ]
        )
