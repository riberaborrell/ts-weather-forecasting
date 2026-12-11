"""Features shared by the methods: the climatology table and the stacked features.

A stacked feature frame has one row per (issue time, lead time) pair. All features
are computed from values at or before the issue time; the per-lead features look up
values at `target - 24h` and `target - 168h`, which are never after the issue time
because the lead is at most 24 hours.
"""

import numpy as np
import pandas as pd

from ts_weather_forecasting.core import HORIZON, HOUR, LEADS

LAGS = [*range(48), 168]
ROLLING_WINDOWS = [6, 24]
# Longest look-back of any feature, plus one hour of margin.
HISTORY_HOURS = max(LAGS) + 2


def climatology_table(temperature: pd.Series, smoothing_days: int = 31) -> np.ndarray:
    """Mean temperature per (day of year, hour), smoothed over the days of the year.

    The means are smoothed per hour with a centred moving average of `smoothing_days`
    days that wraps around the year end. In leap years the dates after February 28
    shift by one day of year; the smoothing makes that negligible.

    Returns:
        Array of shape (366, 24), indexed by `[day_of_year - 1, hour]`.
    """
    times = temperature.index
    means = (
        temperature.groupby([times.day_of_year, times.hour])
        .mean()
        .unstack()
        .reindex(index=range(1, 367), columns=range(24))
        .to_numpy()
    )
    half = smoothing_days // 2
    wrapped = np.take(means, range(-half, 366 + half), axis=0, mode="wrap")
    smoothed = (
        pd.DataFrame(wrapped).rolling(smoothing_days, center=True, min_periods=1).mean()
    )
    return smoothed.to_numpy()[half : half + 366]


def climatology_at(table: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    return table[times.day_of_year - 1, times.hour]


def issue_features(temperature: pd.Series) -> pd.DataFrame:
    """Features known at each issue time: lags and rolling statistics."""
    features = {f"lag_{lag}h": temperature.shift(lag) for lag in LAGS}
    for window in ROLLING_WINDOWS:
        rolling = temperature.rolling(window)
        features[f"mean_{window}h"] = rolling.mean()
        features[f"std_{window}h"] = rolling.std()
    return pd.DataFrame(features)


def stacked_features(
    temperature: pd.Series,
    issue_times: pd.DatetimeIndex,
    leads: np.ndarray,
    climatology: np.ndarray,
) -> pd.DataFrame:
    """One feature row per (issue time, lead) pair.

    Args:
        temperature: Gap-filled hourly series covering the look-back of every issue
            time; it must not extend beyond what is known at the issue times.
        issue_times: Issue time of each row.
        leads: Lead time in hours of each row, 1 to `HORIZON`.
        climatology: Table from `climatology_table`, fitted on training data.
    """
    if leads.min() < 1 or leads.max() > HORIZON:
        raise ValueError(f"Leads must be between 1 and {HORIZON} hours.")
    targets = issue_times + pd.to_timedelta(leads, unit="h")
    frame = issue_features(temperature).reindex(issue_times).reset_index(drop=True)
    target_angle = 2 * np.pi * targets.hour.to_numpy() / 24
    season_angle = 2 * np.pi * targets.day_of_year.to_numpy() / 365.25
    frame = frame.assign(
        lead=leads,
        hour_sin=np.sin(target_angle),
        hour_cos=np.cos(target_angle),
        doy_sin=np.sin(season_angle),
        doy_cos=np.cos(season_angle),
        climatology=climatology_at(climatology, targets),
        anomaly_0h=frame["lag_0h"] - climatology_at(climatology, issue_times),
        same_hour_yesterday=temperature.reindex(targets - 24 * HOUR).to_numpy(),
        same_hour_last_week=temperature.reindex(targets - 168 * HOUR).to_numpy(),
    )
    return frame.astype(np.float32)


def training_frame(
    dataset: pd.DataFrame,
    climatology: np.ndarray,
    leads: list[int] = LEADS,
    start: pd.Timestamp | None = None,
    fraction: float = 1.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """Stacked features and targets for the issue times in `dataset` from `start` on.

    Only real observations are used as issue times. For each lead, a random
    `fraction` of the issue times is kept, to bound the size of the training set
    (all issue times of 2004-2021 give about 3.8 million rows for 24 leads).
    Rows whose target is missing, or whose features touch a long gap, are dropped.
    Targets after the end of `dataset` are missing too, so they never leak in.

    Returns:
        Features and target temperatures (raw observations).
    """
    raw = dataset["temperature_raw"]
    issues = raw.index[raw.notna()]
    if start is not None:
        issues = issues[issues >= start]
    rng = np.random.default_rng(seed)
    sampled = [issues[rng.random(len(issues)) < fraction] for _ in leads]
    issue_times = sampled[0].append(sampled[1:])
    lead_of_row = np.repeat(leads, [len(times) for times in sampled])
    features = stacked_features(
        dataset["temperature"], issue_times, lead_of_row, climatology
    )
    target = pd.Series(
        raw.reindex(issue_times + pd.to_timedelta(lead_of_row, unit="h")).to_numpy(),
        name="target",
    )
    keep = target.notna() & features.notna().all(axis=1)
    return features[keep].reset_index(drop=True), target[keep].reset_index(drop=True)
