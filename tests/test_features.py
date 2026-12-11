import numpy as np
import pandas as pd
import pytest

from conftest import hourly
from ts_weather_forecasting import data
from ts_weather_forecasting.core import LEADS
from ts_weather_forecasting.features import (
    climatology_table,
    issue_features,
    stacked_features,
    training_frame,
)


def test_issue_features_only_look_back(dataset):
    t0 = dataset.index[1000]
    altered = dataset["temperature"].copy()
    altered[altered.index > t0] = 1000.0
    pd.testing.assert_series_equal(
        issue_features(dataset["temperature"]).loc[t0],
        issue_features(altered).loc[t0],
    )


def test_stacked_features_per_lead(dataset):
    temperature = dataset["temperature"]
    t0 = dataset.index[500]
    table = climatology_table(dataset["temperature_raw"])
    features = stacked_features(
        temperature, pd.DatetimeIndex([t0] * 24), np.array(LEADS), table
    )
    assert len(features) == 24
    assert features["lead"].tolist() == LEADS
    assert (features["lag_0h"] == np.float32(temperature[t0])).all()
    np.testing.assert_allclose(
        features["same_hour_yesterday"], temperature.iloc[477:501], rtol=1e-6
    )
    np.testing.assert_allclose(
        features["same_hour_last_week"], temperature.iloc[333:357], rtol=1e-6
    )


def test_stacked_features_reject_leads_beyond_the_horizon(dataset):
    t0 = dataset.index[500]
    table = climatology_table(dataset["temperature_raw"])
    with pytest.raises(ValueError, match="Leads"):
        stacked_features(
            dataset["temperature"], pd.DatetimeIndex([t0]), np.array([25]), table
        )


def test_training_frame_targets_and_dropped_rows():
    # The temperature equals the hour count, so `lag_0h` is the issue hour.
    hours = 24 * 30
    raw = pd.Series(
        np.arange(hours, dtype=float),
        index=pd.date_range("2010-01-01", periods=hours, freq="h", tz="UTC"),
        name="temperature_raw",
    )
    raw.iloc[400:410] = np.nan  # a long gap: no issue times and no targets there
    dataset = data.build_dataset(raw)
    features, target = training_frame(dataset, climatology_table(raw))
    issue_hours = features["lag_0h"].to_numpy()
    target_hours = issue_hours + features["lead"].to_numpy()
    np.testing.assert_array_equal(target, target_hours)
    assert features.notna().all().all()

    # Brute force: a pair is kept if every hour it reads (lags 0-47 and 168, the
    # target, and the target one week earlier) is observed.
    def observed(hour: int) -> bool:
        return 0 <= hour < hours and not 400 <= hour < 410

    expected = {
        (issue, lead)
        for issue in range(hours)
        for lead in LEADS
        if all(
            observed(hour)
            for hour in [*(issue - lag for lag in range(48)), issue - 168]
            + [issue + lead, issue + lead - 168]
        )
    }
    assert (
        set(zip(issue_hours.astype(int), features["lead"].astype(int), strict=True))
        == expected
    )
    assert len(target) == len(expected)


def test_training_frame_start_and_fraction(dataset):
    table = climatology_table(dataset["temperature_raw"])
    full, _ = training_frame(dataset, table)
    start = dataset.index[5000]
    later, _ = training_frame(dataset, table, start=start)
    sampled, _ = training_frame(dataset, table, fraction=0.25)
    assert len(later) == pytest.approx((len(dataset) - 5000) * 24, abs=24 * 24)
    assert len(sampled) == pytest.approx(len(full) / 4, rel=0.05)


def test_training_frame_for_selected_leads(dataset):
    table = climatology_table(dataset["temperature_raw"])
    features, target = training_frame(dataset, table, leads=[3, 7])
    assert set(features["lead"]) == {3, 7}
    assert len(features) == len(target)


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
