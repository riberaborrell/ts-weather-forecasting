"""Baseline methods: persistence and climatology."""

from typing import Self

import numpy as np
import pandas as pd

from ts_weather_forecasting.core import HORIZON, HOUR, DataView, forecast_times


def climatology_table(temperature: pd.Series, smoothing_days: int = 31) -> np.ndarray:
    """Mean temperature per (day of year, hour), smoothed over the days of the year.

    The means are smoothed per hour with a centred moving average of `smoothing_days`
    days that wraps around the year end. In leap years the dates after February 28
    shift by one day of year; the smoothing makes that negligible.

    Returns:
        Array of shape (366, 24), indexed by `[day_of_year - 1, hour]`.
    """
    times = temperature.index
    means = (
        temperature.groupby([times.day_of_year, times.hour])
        .mean()
        .unstack()
        .reindex(index=range(1, 367), columns=range(24))
        .to_numpy()
    )
    half = smoothing_days // 2
    wrapped = np.take(means, range(-half, 366 + half), axis=0, mode="wrap")
    smoothed = (
        pd.DataFrame(wrapped).rolling(smoothing_days, center=True, min_periods=1).mean()
    )
    return smoothed.to_numpy()[half : half + 366]


def climatology_at(table: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    return table[times.day_of_year - 1, times.hour]


class Persistence:
    """The forecast for `t0 + h` is the observation 24 hours earlier, at `t0 + h - 24h`.

    Missing hours in the last 24 hours are filled with the closest earlier value (or
    the closest later one at the start of the day); `t0` itself is always observed.
    """

    name = "persistence"

    def fit(self, view: DataView) -> Self:
        """Nothing to learn."""
        return self

    def predict(self, view: DataView) -> np.ndarray:
        last_day = pd.date_range(view.t0 - (HORIZON - 1) * HOUR, view.t0, freq="h")
        values = view.history["temperature"].reindex(last_day)
        return values.ffill().bfill().to_numpy()


class Climatology:
    """The forecast is the smoothed training mean at the same day of year and hour."""

    name = "climatology"

    def __init__(self) -> None:
        self.table: np.ndarray | None = None

    def fit(self, view: DataView) -> Self:
        self.table = climatology_table(view.history["temperature_raw"])
        return self

    def predict(self, view: DataView) -> np.ndarray:
        return climatology_at(self.table, forecast_times(view.t0))
