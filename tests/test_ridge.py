import numpy as np
import pandas as pd
import pytest

from conftest import assert_trained_without_look_ahead, synthetic_dataset
from ts_weather_forecasting import data
from ts_weather_forecasting.core import LEADS, DataView, run_at, scores
from ts_weather_forecasting.methods.persistence import Persistence
from ts_weather_forecasting.methods.ridge import RidgeRegression


@pytest.fixture(scope="module")
def dataset():
    # Three years before `t0`, like the real data at the earliest allowed `t0`.
    return synthetic_dataset(start="2004-01-01", days=3 * 365 + 60)


@pytest.fixture(scope="module")
def t0():
    return pd.Timestamp("2007-01-10 12:00", tz="UTC")


def test_one_model_per_lead_and_24_finite_forecasts(dataset, t0):
    view = DataView.at(dataset, t0)
    model = RidgeRegression().fit(view)
    assert sorted(model.models) == LEADS
    forecast = model.predict(view)
    assert forecast.shape == (24,)
    assert np.isfinite(forecast).all()


def test_trained_without_look_ahead(dataset, t0):
    assert_trained_without_look_ahead(RidgeRegression, dataset, t0)


def test_beats_persistence_after_t0(dataset, t0):
    ridge = run_at(RidgeRegression(), dataset, t0, evaluation_days=40)
    persistence = run_at(Persistence(), dataset, t0, evaluation_days=40)
    assert scores(ridge.errors)["mae"] < 0.8 * scores(persistence.errors)["mae"]


def test_forecast_is_defined_after_a_long_gap(dataset, t0):
    model = RidgeRegression().fit(DataView.at(dataset, t0))
    raw = dataset["temperature_raw"].copy()
    gap_end = dataset.index.get_loc(t0) - 5
    raw.iloc[gap_end - 10 : gap_end] = np.nan  # too long to be interpolated
    forecast = model.predict(DataView.at(data.build_dataset(raw), t0))
    assert np.isfinite(forecast).all()
