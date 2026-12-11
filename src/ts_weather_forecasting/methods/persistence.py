"""Persistence baseline: tomorrow repeats today."""

from typing import Self

import numpy as np
import pandas as pd

from ts_weather_forecasting.core import HORIZON, HOUR, DataView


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
