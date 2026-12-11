import numpy as np
import pandas as pd
import pytest

from conftest import assert_trained_without_look_ahead, synthetic_dataset
from ts_weather_forecasting import data
from ts_weather_forecasting.core import HOUR, DataView, forecast_times, run_at, scores
from ts_weather_forecasting.features import climatology_at
from ts_weather_forecasting.methods.autoregressive import (
    LAGS,
    TRAINING_YEARS,
    Autoregressive,
    anomalies,
)
from ts_weather_forecasting.methods.persistence import Persistence


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset(start="2004-01-01", days=3 * 365 + 60)


@pytest.fixture(scope="module")
def t0():
    return pd.Timestamp("2007-01-10 12:00", tz="UTC")


def ar1_dataset(phi: float, days: int = 3 * 365 + 60) -> pd.DataFrame:
    """A fixed yearly cycle plus an AR(1) anomaly with coefficient `phi`."""
    index = pd.date_range("2004-01-01", periods=24 * days, freq="h", tz="UTC")
    noise = np.random.default_rng(0).normal(0, 1, len(index))
    anomaly = np.zeros(len(index))
    for i in range(1, len(index)):
        anomaly[i] = phi * anomaly[i - 1] + noise[i]
    cycle = 10 + 8 * np.sin(2 * np.pi * np.arange(len(index)) / (24 * 365.25))
    raw = pd.Series(cycle + anomaly, index=index, name="temperature_raw")
    return data.build_dataset(raw)


def test_24_finite_forecasts(dataset, t0):
    view = DataView.at(dataset, t0)
    forecast = Autoregressive().fit(view).predict(view)
    assert forecast.shape == (24,)
    assert np.isfinite(forecast).all()


def test_trained_without_look_ahead(dataset, t0):
    assert_trained_without_look_ahead(Autoregressive, dataset, t0)


def test_recovers_an_ar1_process_and_iterates_it():
    dataset = ar1_dataset(phi=0.9)
    t0 = pd.Timestamp("2007-01-10 12:00", tz="UTC")
    view = DataView.at(dataset, t0)
    model = Autoregressive().fit(view)
    np.testing.assert_allclose(model.model.coef_, [0.9, 0, 0, 0, 0], atol=0.05)
    # Iterating the one-step model decays the anomaly at `t0` geometrically.
    anomaly_t0 = anomalies(view.history["temperature"], model.climatology).iloc[-1]
    expected = anomaly_t0 * 0.9 ** np.arange(1, 25)
    forecast_anomaly = model.predict(view) - climatology_at(
        model.climatology, forecast_times(t0)
    )
    np.testing.assert_allclose(forecast_anomaly, expected, atol=0.3)


def test_trains_on_the_recent_years_only(dataset, t0):
    # The gap-filled inputs before the window (and its lag look-back) are unused; the
    # climatology comes from the raw column, which is left unchanged.
    cutoff = t0 - pd.DateOffset(years=TRAINING_YEARS) - max(LAGS) * HOUR
    older = dataset.copy()
    older.loc[older.index < cutoff, "temperature"] += 100.0
    np.testing.assert_array_equal(
        Autoregressive().fit(DataView.at(older, t0)).model.coef_,
        Autoregressive().fit(DataView.at(dataset, t0)).model.coef_,
    )


def test_beats_persistence_after_t0(dataset, t0):
    ar = run_at(Autoregressive(), dataset, t0, evaluation_days=40)
    persistence = run_at(Persistence(), dataset, t0, evaluation_days=40)
    assert scores(ar.errors)["mae"] < scores(persistence.errors)["mae"]


def test_forecast_is_defined_after_a_long_gap(dataset, t0):
    model = Autoregressive().fit(DataView.at(dataset, t0))
    raw = dataset["temperature_raw"].copy()
    gap_end = dataset.index.get_loc(t0) - 5
    raw.iloc[gap_end - 10 : gap_end] = np.nan
    forecast = model.predict(DataView.at(data.build_dataset(raw), t0))
    assert np.isfinite(forecast).all()
