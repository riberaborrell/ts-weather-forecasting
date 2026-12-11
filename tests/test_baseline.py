import numpy as np
import pandas as pd
import pytest

from conftest import assert_no_look_ahead, assert_trained_without_look_ahead
from ts_weather_forecasting import data
from ts_weather_forecasting.baseline import (
    Climatology,
    Persistence,
    climatology_at,
    climatology_table,
)
from ts_weather_forecasting.core import LEADS, DataView, forecast_times


def hourly(values: np.ndarray, start: str = "2010-01-01") -> pd.Series:
    index = pd.date_range(start, periods=len(values), freq="h", tz="UTC", name="time")
    return pd.Series(values, index=index, name="temperature_raw", dtype=float)


def test_persistence_repeats_the_last_24_hours():
    dataset = data.build_dataset(hourly(np.arange(24 * 5)))
    t0 = dataset.index[100]
    forecast = Persistence().predict(DataView.at(dataset, t0))
    np.testing.assert_array_equal(forecast, 100 + np.array(LEADS) - 24)


def test_persistence_fills_missing_hours_with_the_previous_value():
    values = np.arange(24 * 5, dtype=float)
    values[90:95] = np.nan  # longer than the interpolation limit
    dataset = data.build_dataset(hourly(values))
    forecast = Persistence().predict(DataView.at(dataset, dataset.index[100]))
    # The forecast for t0 + h repeats hour 76 + h, so leads 14-18 hit the gap.
    np.testing.assert_array_equal(forecast[13:18], 89.0)
    np.testing.assert_array_equal(forecast[18:], np.arange(95, 101))


def test_persistence_has_no_look_ahead(dataset):
    assert_no_look_ahead(Persistence(), dataset, dataset.index[3000])


def test_climatology_table_keeps_a_pattern_that_repeats_every_day():
    temperature = hourly(np.tile(np.arange(24), 3 * 366))
    table = climatology_table(temperature)
    assert table.shape == (366, 24)
    np.testing.assert_allclose(table, np.tile(np.arange(24), (366, 1)))


def test_climatology_table_smooths_across_the_year_end():
    temperature = hourly(np.zeros(24 * 365), start="2011-01-01")
    temperature[temperature.index.day_of_year == 1] = 31.0
    table = climatology_table(temperature, smoothing_days=31)
    # Day 366 does not occur in 2011: it is skipped by the windows that contain it,
    # and filled by the smoothing itself.
    smoothed = table[:, 0]
    np.testing.assert_allclose(
        smoothed[[0, 15, 364, 365]], [31 / 30, 1, 31 / 30, 31 / 30]
    )
    np.testing.assert_allclose(smoothed[16:351], 0.0)
    assert smoothed[351] > 0


def test_climatology_predicts_the_table_at_the_forecast_times(dataset):
    t0 = dataset.index[2000]
    model = Climatology().fit(DataView.at(dataset, t0))
    np.testing.assert_array_equal(
        model.predict(DataView.at(dataset, t0)),
        climatology_at(model.table, forecast_times(t0)),
    )
    assert_no_look_ahead(model, dataset, t0)


def test_climatology_is_fitted_on_the_view_only(dataset):
    t0 = dataset.index[24 * 200]
    model = Climatology().fit(DataView.at(dataset, t0))
    np.testing.assert_array_equal(
        model.table, climatology_table(dataset["temperature_raw"].loc[:t0])
    )


@pytest.mark.parametrize("method_class", [Persistence, Climatology])
def test_baselines_are_trained_without_look_ahead(method_class, dataset):
    assert_trained_without_look_ahead(method_class, dataset, dataset.index[24 * 300])
