"""Autoregressive model on the anomalies from the climatology."""

from typing import Self

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ts_weather_forecasting.core import HOUR, LEADS, DataView, forecast_times
from ts_weather_forecasting.features import climatology_at, climatology_table

LAGS = [1, 2, 3, 24, 48]
# The anomaly dynamics change little over the years, and a short window keeps
# training fast; the climatology is still fitted on all data up to `t0`.
TRAINING_YEARS = 2


def anomalies(temperature: pd.Series, climatology: np.ndarray) -> pd.Series:
    return temperature - climatology_at(climatology, temperature.index)


def lagged(anomaly: pd.Series) -> pd.DataFrame:
    """The anomaly at `t - lag` for each lag, as the inputs for time `t`."""
    return pd.DataFrame({f"lag_{lag}h": anomaly.shift(lag) for lag in LAGS})


class Autoregressive:
    """AR model on `temperature - climatology` with fixed lags, iterated 24 times.

    A one-step linear model predicts the anomaly at `t` from the anomalies at the
    lags in `LAGS`. The forecast feeds each prediction back as an input for the
    next hour, then adds the climatology back. Lags of 24h and more always refer to
    observed hours, since the lead is at most 24h.
    """

    name = "ar"

    def __init__(self) -> None:
        self.climatology: np.ndarray | None = None
        self.model: LinearRegression | None = None

    def fit(self, view: DataView) -> Self:
        self.climatology = climatology_table(view.history["temperature_raw"])
        start = view.t0 - pd.DateOffset(years=TRAINING_YEARS)
        recent = view.history.loc[start - max(LAGS) * HOUR :]
        # Inputs may be interpolated, targets are raw observations; rows touching
        # a long gap are missing and dropped.
        inputs = lagged(anomalies(recent["temperature"], self.climatology))
        target = anomalies(recent["temperature_raw"], self.climatology)
        keep = (inputs.index >= start) & inputs.notna().all(axis=1) & target.notna()
        self.model = LinearRegression().fit(inputs[keep], target[keep])
        return self

    def predict(self, view: DataView) -> np.ndarray:
        # A long gap in the look-back is filled with the last value before it, so
        # that the forecast stays defined.
        temperature = view.history["temperature"].iloc[-max(LAGS) :].ffill().bfill()
        values = list(anomalies(temperature, self.climatology))
        coefficients = self.model.coef_
        for _ in LEADS:
            inputs = np.array([values[-lag] for lag in LAGS])
            values.append(self.model.intercept_ + coefficients @ inputs)
        return np.array(values[-len(LEADS) :]) + climatology_at(
            self.climatology, forecast_times(view.t0)
        )
