import numpy as np
import pandas as pd
import pytest

from conftest import altered_after
from ts_weather_forecasting import data
from ts_weather_forecasting.core import (
    EARLIEST_T0,
    HORIZON,
    HOUR,
    LEADS,
    DataView,
    backtest,
    check_t0,
    evaluation_issue_times,
    forecast_times,
    latest_observation,
    latest_t0,
    run_at,
    scores,
    scores_by_lead,
)


def utc(time: str) -> pd.Timestamp:
    return pd.Timestamp(time, tz="UTC")


def linear_dataset(start: str = "2006-12-01", hours: int = 24 * 90) -> pd.DataFrame:
    """Temperature equal to the hour count, so every error is known exactly.

    It ends on 2007-02-28 23:00, so the valid present times run from 2007-01-01
    00:00 to 2007-01-29 23:00.
    """
    index = pd.date_range(start, periods=hours, freq="h", tz="UTC", name="time")
    raw = pd.Series(np.arange(hours, dtype=float), index=index, name="temperature_raw")
    return data.build_dataset(raw)


def with_gap(dataset: pd.DataFrame, start: str, hours: int) -> pd.DataFrame:
    raw = dataset["temperature_raw"].copy()
    raw[utc(start) : utc(start) + (hours - 1) * HOUR] = np.nan
    return data.build_dataset(raw)


class LastValue:
    """Repeats the value at the issue time: on the linear series the error is -lead."""

    name = "last_value"

    def fit(self, view: DataView) -> "LastValue":
        return self

    def predict(self, view: DataView) -> np.ndarray:
        return np.full(HORIZON, view.history["temperature"].iloc[-1])


class MeanOfHistory:
    """Learns the mean of its training data; records every view it receives."""

    name = "mean_of_history"

    def __init__(self) -> None:
        self.fit_views: list[pd.Timestamp] = []
        self.predict_views: list[pd.Timestamp] = []

    def fit(self, view: DataView) -> "MeanOfHistory":
        self.fit_views.append(view.history.index[-1])
        self.mean = view.history["temperature_raw"].mean()
        return self

    def predict(self, view: DataView) -> np.ndarray:
        self.predict_views.append(view.history.index[-1])
        return np.full(HORIZON, self.mean)


def test_data_view_contains_nothing_after_t0(dataset):
    t0 = dataset.index[500]
    view = DataView.at(dataset, t0)
    assert view.history.index[-1] == t0
    assert len(view.history) == 501


def test_data_view_rejects_history_after_t0(dataset):
    with pytest.raises(ValueError, match="after t0"):
        DataView(dataset.index[10], dataset)


def test_forecast_times_are_the_next_24_hours():
    times = forecast_times(utc("2007-03-01 12:00"))
    assert len(times) == HORIZON
    assert times[0] == utc("2007-03-01 13:00")
    assert times[-1] == utc("2007-03-02 12:00")


def test_check_t0_accepts_a_valid_time_and_returns_utc():
    dataset = linear_dataset()
    assert check_t0(dataset, "2007-01-10 12:00") == utc("2007-01-10 12:00")
    assert check_t0(dataset, "2007-01-10 13:00+01:00") == utc("2007-01-10 12:00")


def test_check_t0_range():
    dataset = linear_dataset()
    assert latest_t0(dataset) == utc("2007-01-29 23:00")
    assert check_t0(dataset, EARLIEST_T0) == EARLIEST_T0
    assert check_t0(dataset, "2007-01-29 23:00") == utc("2007-01-29 23:00")
    with pytest.raises(ValueError, match="too early"):
        check_t0(dataset, "2006-12-31 23:00")
    with pytest.raises(ValueError, match="too late"):
        check_t0(dataset, "2007-01-30 00:00")
    with pytest.raises(ValueError, match="too late"):
        check_t0(dataset, "2007-01-25 00:00", evaluation_days=40)


@pytest.mark.parametrize(
    ("t0", "message"),
    [
        ("2007-01-10 12:30", "full hour"),
        ("2007-01-10 13:00", "interpolated"),
        ("2007-01-15 03:00", "missing"),
    ],
)
def test_check_t0_rejects_invalid_times(t0, message):
    dataset = with_gap(linear_dataset(), "2007-01-10 13:00", 2)
    dataset = with_gap(dataset, "2007-01-15 00:00", 10)
    with pytest.raises(ValueError, match=message):
        check_t0(dataset, t0)


def test_latest_t0_uses_the_last_real_observation():
    dataset = linear_dataset()
    dataset = with_gap(dataset, str(dataset.index[-5]), 5)
    assert latest_t0(dataset) == dataset.index[-6] - pd.Timedelta(days=30)


def test_latest_observation_skips_gaps(dataset):
    dataset = with_gap(dataset, str(dataset.index[-3]), 3)
    time, value = latest_observation(DataView.at(dataset, dataset.index[-1]))
    assert time == dataset.index[-4]
    assert value == dataset["temperature_raw"].iloc[-4]


def test_evaluation_issue_times_start_at_t0():
    t0 = utc("2007-03-01 12:00")
    times = evaluation_issue_times(t0, 30)
    assert len(times) == 30
    assert times[0] == t0
    assert times[-1] == t0 + pd.Timedelta(days=29)
    assert (times.hour == 12).all()


def test_backtest_gives_exact_errors_on_a_linear_series():
    dataset = linear_dataset()
    issue_times = pd.date_range("2007-01-05", periods=10, freq="D", tz="UTC")
    errors = backtest(LastValue(), dataset, issue_times)
    assert errors.index.equals(issue_times)
    assert list(errors.columns) == LEADS
    np.testing.assert_array_equal(errors.to_numpy(), -np.tile(LEADS, (10, 1)))
    leads = np.array(LEADS)
    assert scores(errors) == {
        "mae": 12.5,
        "rmse": pytest.approx(np.sqrt(np.mean(leads**2))),
        "forecasts": 10,
        "scored_hours": 240,
    }
    np.testing.assert_allclose(scores_by_lead(errors)["mae"], leads)


def test_backtest_skips_issue_times_without_observation_and_unscored_hours():
    dataset = with_gap(linear_dataset(), "2007-01-06 00:00", 2)  # interpolated
    dataset = with_gap(dataset, "2007-01-07 00:00", 6)  # left missing
    dataset = with_gap(dataset, "2007-01-08 05:00", 3)  # inside a forecast
    issue_times = pd.date_range("2007-01-05", periods=4, freq="D", tz="UTC")
    errors = backtest(LastValue(), dataset, issue_times)
    assert errors.index.equals(issue_times[[0, 3]])
    assert errors.loc[utc("2007-01-08")].isna().tolist() == [
        lead in (5, 6, 7) for lead in LEADS
    ]
    # The first forecast ends at the interpolated hour, which is not scored either.
    assert errors.loc[utc("2007-01-05")].isna().sum() == 1
    assert scores(errors)["scored_hours"] == 23 + 21


def test_backtest_gives_nan_errors_after_the_end_of_the_data():
    dataset = linear_dataset()
    errors = backtest(LastValue(), dataset, [dataset.index[-10]])
    assert errors.iloc[0].notna().sum() == 9


def test_run_at_trains_once_at_t0_and_evaluates_after_t0():
    dataset = linear_dataset()
    t0 = utc("2007-01-10 12:00")  # hour 972 of the series
    method = MeanOfHistory()
    run = run_at(method, dataset, t0)

    assert method.fit_views == [t0]
    assert method.predict_views == list(evaluation_issue_times(t0))
    assert run.name == "mean_of_history"
    assert run.t0 == t0
    assert run.fit_seconds >= 0

    # The mean of the hours 0..972 is 486; the observation at t0 + k days + h is
    # 972 + 24 k + h.
    assert run.forecast.index.equals(forecast_times(t0))
    np.testing.assert_array_equal(run.forecast, 486.0)
    days = np.arange(30)[:, None]
    np.testing.assert_array_equal(
        run.errors.to_numpy(), 486.0 - (972 + 24 * days + np.array(LEADS))
    )
    assert run.forecast_errors.index.tolist() == [t0]
    np.testing.assert_array_equal(
        run.forecast_errors.to_numpy()[0], 486.0 - (972 + np.array(LEADS))
    )


def test_run_at_trains_without_data_after_t0():
    dataset = linear_dataset()
    t0 = utc("2007-01-10 12:00")
    run = run_at(MeanOfHistory(), dataset, t0)
    altered_run = run_at(MeanOfHistory(), altered_after(dataset, t0), t0)
    pd.testing.assert_series_equal(run.forecast, altered_run.forecast)
    pd.testing.assert_frame_equal(run.forecasts, altered_run.forecasts)


def test_run_at_validates_t0():
    with pytest.raises(ValueError, match="too early"):
        run_at(LastValue(), linear_dataset(), "2006-12-20 00:00")
