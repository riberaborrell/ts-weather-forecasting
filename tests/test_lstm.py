import numpy as np
import pandas as pd
import pytest

from conftest import assert_trained_without_look_ahead, synthetic_dataset
from ts_weather_forecasting import data
from ts_weather_forecasting.core import DataView
from ts_weather_forecasting.methods import lstm
from ts_weather_forecasting.methods.lstm import INPUT_HOURS, LSTM


@pytest.fixture(scope="module", autouse=True)
def small_settings():
    """Fewer epochs and a shorter training window, to keep the tests fast."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lstm, "MAX_EPOCHS", 2)
        patch.setattr(lstm, "TRAINING_YEARS", 1)
        yield


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset(start="2004-01-01", days=3 * 365 + 60)


@pytest.fixture(scope="module")
def t0():
    return pd.Timestamp("2007-01-10 12:00", tz="UTC")


@pytest.fixture(scope="module")
def model(dataset, t0):
    return LSTM().fit(DataView.at(dataset, t0))


def test_24_finite_forecasts(model, dataset, t0):
    forecast = model.predict(DataView.at(dataset, t0))
    assert forecast.shape == (24,)
    assert np.isfinite(forecast).all()


def test_trained_without_look_ahead(dataset, t0):
    assert_trained_without_look_ahead(LSTM, dataset, t0)


def test_predict_only_needs_the_recent_history(model, dataset, t0):
    position = dataset.index.get_loc(t0)
    np.testing.assert_array_equal(
        model.predict(DataView.at(dataset, t0)),
        model.predict(DataView.at(dataset.iloc[position + 1 - INPUT_HOURS :], t0)),
    )


def test_forecast_is_defined_after_a_long_gap(model, dataset, t0):
    raw = dataset["temperature_raw"].copy()
    gap_end = dataset.index.get_loc(t0) - 5
    raw.iloc[gap_end - 10 : gap_end] = np.nan  # too long to be interpolated
    forecast = model.predict(DataView.at(data.build_dataset(raw), t0))
    assert np.isfinite(forecast).all()
