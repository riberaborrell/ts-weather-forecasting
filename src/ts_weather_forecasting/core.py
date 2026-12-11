"""Core of the present-time simulation: data view, method interface, run and scores.

At a present time `t0`, every method is trained from scratch on the observations up
to `t0` and issues a 24h forecast. It is then evaluated on the 30 days after `t0`:
the model trained at `t0` issues a forecast every day, each from the observations up
to its own issue time, and is scored against what was observed afterwards.

`DataView.at` is the single place where later data is cut off; methods only ever
receive a `DataView`, both to fit and to predict.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Protocol, Self

import numpy as np
import pandas as pd

HORIZON = 24
LEADS = list(range(1, HORIZON + 1))
HOUR = pd.Timedelta(hours=1)

# At least three years of training data, so that the climatology is meaningful.
EARLIEST_T0 = pd.Timestamp("2007-01-01", tz="UTC")
EVALUATION_DAYS = 30


@dataclass(frozen=True)
class DataView:
    """The observations known at time `t0`: everything up to and including `t0`.

    The gap-filled `temperature` column is leak-free inside the view as long as `t0` is
    a real observation: every interpolated gap before `t0` then also ends before `t0`.
    """

    t0: pd.Timestamp
    history: pd.DataFrame

    def __post_init__(self) -> None:
        if len(self.history) and self.history.index[-1] > self.t0:
            raise ValueError(f"History contains data after t0 = {self.t0}.")

    @classmethod
    def at(cls, dataset: pd.DataFrame, t0: pd.Timestamp) -> Self:
        return cls(t0, dataset.loc[:t0])


class Method(Protocol):
    """Interface every forecasting method implements."""

    name: ClassVar[str]

    def fit(self, view: DataView) -> Self:
        """Train from scratch on the observations in the view."""
        ...

    def predict(self, view: DataView) -> np.ndarray:
        """Return the `HORIZON` forecasts for `view.t0 + 1h, ..., view.t0 + 24h`.

        Must not change the fitted state: during the evaluation after `t0`, the
        views reach beyond the training data.
        """
        ...


@dataclass(frozen=True)
class Run:
    """A method trained at `t0`: its forecast at `t0` and its evaluation after `t0`.

    Attributes:
        name: Name of the method.
        t0: Present time.
        forecasts: Forecasts of the evaluation, one row per issue time (the first is
            `t0`) and one column per lead time in hours.
        errors: Forecasts minus raw observations, NaN where nothing was observed.
        fit_seconds: Training time.
    """

    name: str
    t0: pd.Timestamp
    forecasts: pd.DataFrame
    errors: pd.DataFrame
    fit_seconds: float

    @property
    def forecast(self) -> pd.Series:
        """The 24h forecast issued at `t0`, indexed by the forecast times."""
        return pd.Series(
            self.forecasts.loc[self.t0].to_numpy(),
            index=forecast_times(self.t0),
            name=self.name,
        )

    @property
    def forecast_errors(self) -> pd.DataFrame:
        """Errors of the forecast issued at `t0` (one row)."""
        return self.errors.loc[[self.t0]]


def forecast_times(t0: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(t0 + HOUR, periods=HORIZON, freq="h", name="time")


def to_utc(time: str | pd.Timestamp) -> pd.Timestamp:
    """Parse a time; naive times are taken as UTC."""
    time = pd.Timestamp(time)
    return time.tz_localize("UTC") if time.tzinfo is None else time.tz_convert("UTC")


def is_real_observation(dataset: pd.DataFrame, time: pd.Timestamp) -> bool:
    """Whether `time` has a measured value (neither missing nor interpolated)."""
    return time in dataset.index and bool(pd.notna(dataset.at[time, "temperature_raw"]))


def latest_t0(
    dataset: pd.DataFrame, evaluation_days: int = EVALUATION_DAYS
) -> pd.Timestamp:
    """Latest present time whose evaluation can be fully scored."""
    last = dataset["temperature_raw"].last_valid_index()
    return last - pd.Timedelta(days=evaluation_days)


def check_t0(
    dataset: pd.DataFrame,
    t0: str | pd.Timestamp,
    evaluation_days: int = EVALUATION_DAYS,
) -> pd.Timestamp:
    """Validate a present time and return it as a UTC timestamp.

    Raises:
        ValueError: if `t0` is not on a full hour, before `EARLIEST_T0`, too late for
            an evaluation of `evaluation_days` days, or not a real observation.
    """
    t0 = to_utc(t0)
    if t0 != t0.floor("h"):
        raise ValueError(f"Present time {t0} must be on a full hour.")
    if t0 < EARLIEST_T0:
        raise ValueError(
            f"Present time {t0} is too early: at least three years of training data "
            f"are needed, so the earliest present time is {EARLIEST_T0:%Y-%m-%d %H:%M}."
        )
    latest = latest_t0(dataset, evaluation_days)
    if t0 > latest:
        raise ValueError(
            f"Present time {t0} is too late: the evaluation needs {evaluation_days} "
            f"days of observations after it, so the latest present time is "
            f"{latest:%Y-%m-%d %H:%M}."
        )
    if not is_real_observation(dataset, t0):
        reason = "interpolated" if dataset.at[t0, "interpolated"] else "missing"
        raise ValueError(f"The observation at {t0} is {reason}; choose another time.")
    return t0


def latest_observation(view: DataView) -> tuple[pd.Timestamp, float]:
    """The last real observation in the view."""
    raw = view.history["temperature_raw"]
    time = raw.last_valid_index()
    return time, float(raw[time])


def evaluation_issue_times(
    t0: pd.Timestamp, evaluation_days: int = EVALUATION_DAYS
) -> pd.DatetimeIndex:
    """Issue times at the hour of `t0`, on `t0` and the following days."""
    days = pd.to_timedelta(np.arange(evaluation_days), unit="D")
    return pd.DatetimeIndex(t0 + days, name="issue_time")


def forecasts(
    method: Method, dataset: pd.DataFrame, issue_times: Sequence[pd.Timestamp]
) -> pd.DataFrame:
    """Forecast at each issue time that is a real observation (others are skipped).

    Returns:
        One row per issue time and one column per lead time in hours.
    """
    rows = {
        time: method.predict(DataView.at(dataset, time))
        for time in issue_times
        if is_real_observation(dataset, time)
    }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=LEADS)
    frame.index = pd.DatetimeIndex(frame.index, name="issue_time")
    frame.columns.name = "lead"
    return frame


def forecast_errors(forecasts: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """Forecasts minus raw observations; NaN for hours without an observation."""
    truth = dataset["temperature_raw"]
    observed = np.array([truth.reindex(forecast_times(t)) for t in forecasts.index])
    return forecasts - observed.reshape(forecasts.shape)


def backtest(
    method: Method, dataset: pd.DataFrame, issue_times: Sequence[pd.Timestamp]
) -> pd.DataFrame:
    """Errors of the forecasts of a fitted method at the given issue times."""
    return forecast_errors(forecasts(method, dataset, issue_times), dataset)


def run_at(
    method: Method,
    dataset: pd.DataFrame,
    t0: str | pd.Timestamp,
    evaluation_days: int = EVALUATION_DAYS,
) -> Run:
    """Train `method` at `t0`, forecast at `t0`, and evaluate it after `t0`.

    The method is fitted once, on `DataView.at(dataset, t0)`, and not refitted
    during the evaluation.
    """
    t0 = check_t0(dataset, t0, evaluation_days)
    start = time.perf_counter()
    method.fit(DataView.at(dataset, t0))
    fit_seconds = time.perf_counter() - start
    predicted = forecasts(method, dataset, evaluation_issue_times(t0, evaluation_days))
    return Run(
        method.name, t0, predicted, forecast_errors(predicted, dataset), fit_seconds
    )


def scores(errors: pd.DataFrame) -> dict[str, float]:
    """MAE and RMSE over all issue and lead times, ignoring unscored hours."""
    values = errors.to_numpy(dtype=float)
    return {
        "mae": float(np.nanmean(np.abs(values))),
        "rmse": float(np.sqrt(np.nanmean(values**2))),
        "forecasts": len(errors),
        "scored_hours": int(np.isfinite(values).sum()),
    }


def scores_by_lead(errors: pd.DataFrame) -> pd.DataFrame:
    """MAE and RMSE per lead time."""
    return pd.DataFrame(
        {"mae": errors.abs().mean(), "rmse": np.sqrt((errors**2).mean())}
    )
