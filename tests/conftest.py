import numpy as np
import pandas as pd
import pytest

from ts_weather_forecasting import data
from ts_weather_forecasting.core import DataView


def synthetic_dataset(
    start: str = "2020-01-01", days: int = 400, seed: int = 0
) -> pd.DataFrame:
    """Daily and yearly cycles plus noise, in the format of `data.build_dataset`."""
    index = pd.date_range(start, periods=24 * days, freq="h", tz="UTC", name="time")
    hours = np.arange(len(index))
    temperature = (
        10
        + 8 * np.sin(2 * np.pi * hours / (24 * 365.25))
        + 4 * np.sin(2 * np.pi * hours / 24)
        + np.random.default_rng(seed).normal(0, 0.5, len(index))
    )
    raw = pd.Series(temperature, index=index, name="temperature_raw")
    return data.build_dataset(raw)


def hourly(values: np.ndarray, start: str = "2010-01-01") -> pd.Series:
    """A raw hourly series with the given values, in the format of the DWD data."""
    index = pd.date_range(start, periods=len(values), freq="h", tz="UTC", name="time")
    return pd.Series(values, index=index, name="temperature_raw", dtype=float)


@pytest.fixture
def dataset() -> pd.DataFrame:
    return synthetic_dataset()


def altered_after(dataset: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """A copy of `dataset` with absurd temperatures after `t0`."""
    altered = dataset.copy()
    altered.loc[altered.index > t0, ["temperature_raw", "temperature"]] = 1000.0
    return altered


def assert_no_look_ahead(model, dataset: pd.DataFrame, t0: pd.Timestamp) -> None:
    """The forecast at `t0` must not change when all data after `t0` is altered."""
    np.testing.assert_array_equal(
        model.predict(DataView.at(dataset, t0)),
        model.predict(DataView.at(altered_after(dataset, t0), t0)),
    )


def assert_trained_without_look_ahead(
    method_class, dataset: pd.DataFrame, t0: pd.Timestamp
) -> None:
    """A method trained at `t0` must not depend on data after `t0`.

    Two instances are trained at `t0`, one on data altered after `t0`. Both must then
    give the same forecasts, at `t0` and at later issue times (with the same inputs).
    """
    trained = method_class().fit(DataView.at(dataset, t0))
    trained_on_altered = method_class().fit(DataView.at(altered_after(dataset, t0), t0))
    for issue_time in [t0, t0 + pd.Timedelta(days=1), t0 + pd.Timedelta(days=10)]:
        view = DataView.at(dataset, issue_time)
        np.testing.assert_array_equal(
            trained.predict(view), trained_on_altered.predict(view)
        )
