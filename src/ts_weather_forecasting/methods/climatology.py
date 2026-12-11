"""Climatology baseline: the normal temperature for the time of year and day."""

from typing import Self

import numpy as np

from ts_weather_forecasting.core import DataView, forecast_times
from ts_weather_forecasting.features import climatology_at, climatology_table


class Climatology:
    """The forecast is the smoothed training mean at the same day of year and hour.

    See `docs/CLIMATOLOGY.md` for how the table is built.
    """

    name = "climatology"

    def __init__(self) -> None:
        self.table: np.ndarray | None = None

    def fit(self, view: DataView) -> Self:
        self.table = climatology_table(view.history["temperature_raw"])
        return self

    def predict(self, view: DataView) -> np.ndarray:
        return climatology_at(self.table, forecast_times(view.t0))
