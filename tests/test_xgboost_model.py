import numpy as np
import pandas as pd
import pytest

from conftest import assert_trained_without_look_ahead, synthetic_dataset
from ts_weather_forecasting import data
from ts_weather_forecasting.core import DataView, run_at, scores
from ts_weather_forecasting.features import HISTORY_HOURS
from ts_weather_forecasting.methods import xgboost_model
from ts_weather_forecasting.methods.persistence import Persistence
from ts_weather_forecasting.methods.xgboost_model import XGBoost


@pytest.fixture(scope="module", autouse=True)
def small_settings():
    """Smaller trees and fewer of them, to keep the tests fast; same procedure."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(xgboost_model.PARAMS, "max_depth", 4)
        patch.setitem(xgboost_model.PARAMS, "learning_rate", 0.2)
        patch.setattr(xgboost_model, "MAX_TREES", 200)
        patch.setattr(xgboost_model, "EARLY_STOPPING_ROUNDS", 10)
        yield


@pytest.fixture(scope="module")
def dataset():
    # Three years before `t0`, like the real data at the earliest allowed `t0`.
    return synthetic_dataset(start="2004-01-01", days=3 * 365 + 60)


@pytest.fixture(scope="module")
def t0():
    return pd.Timestamp("2007-01-10 12:00", tz="UTC")


@pytest.fixture(scope="module")
def model(dataset, t0):
    return XGBoost().fit(DataView.at(dataset, t0))


def test_24_finite_forecasts(model, dataset, t0):
    forecast = model.predict(DataView.at(dataset, t0))
    assert forecast.shape == (24,)
    assert np.isfinite(forecast).all()


def test_refit_uses_the_early_stopped_number_of_trees(model):
    assert 0 < model.trees < xgboost_model.MAX_TREES
    assert model.booster.num_boosted_rounds() == model.trees


def test_trained_without_look_ahead(dataset, t0):
    assert_trained_without_look_ahead(XGBoost, dataset, t0)


def test_beats_persistence_after_t0(dataset, t0):
    xgboost = run_at(XGBoost(), dataset, t0, evaluation_days=40)
    persistence = run_at(Persistence(), dataset, t0, evaluation_days=40)
    assert scores(xgboost.errors)["mae"] < 0.8 * scores(persistence.errors)["mae"]


def test_predict_only_needs_the_recent_history(model, dataset, t0):
    position = dataset.index.get_loc(t0)
    np.testing.assert_array_equal(
        model.predict(DataView.at(dataset, t0)),
        model.predict(DataView.at(dataset.iloc[position + 1 - HISTORY_HOURS :], t0)),
    )


def test_forecast_is_defined_after_a_long_gap(model, dataset, t0):
    raw = dataset["temperature_raw"].copy()
    gap_end = dataset.index.get_loc(t0) - 5
    raw.iloc[gap_end - 10 : gap_end] = np.nan  # too long to be interpolated
    forecast = model.predict(DataView.at(data.build_dataset(raw), t0))
    assert np.isfinite(forecast).all()
