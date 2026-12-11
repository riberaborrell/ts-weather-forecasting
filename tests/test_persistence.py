import numpy as np

from conftest import assert_no_look_ahead, assert_trained_without_look_ahead, hourly
from ts_weather_forecasting import data
from ts_weather_forecasting.core import LEADS, DataView
from ts_weather_forecasting.methods.persistence import Persistence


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


def test_persistence_is_trained_without_look_ahead(dataset):
    assert_trained_without_look_ahead(Persistence, dataset, dataset.index[24 * 300])
