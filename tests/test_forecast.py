import dataclasses

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_dataset
from ts_weather_forecasting import data, forecast
from ts_weather_forecasting.core import HOUR, forecast_times, run_at, scores
from ts_weather_forecasting.methods.persistence import Persistence

T0 = "2007-01-10 12:00"
METHODS = ("persistence", "climatology", "ridge")


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset(start="2004-01-01", days=3 * 365 + 60)


@pytest.fixture(scope="module")
def data_dir(dataset, tmp_path_factory):
    """A data folder with a cached dataset, so that nothing is downloaded."""
    directory = tmp_path_factory.mktemp("data")
    dataset.to_parquet(data.dataset_path(directory))
    return directory


@pytest.fixture(scope="module")
def runs(data_dir):
    return forecast.forecast(T0, window_days=10, methods=METHODS, data_dir=data_dir)


def test_runs_the_selected_methods_in_order(runs):
    assert list(runs) == list(METHODS)
    assert all(run.t0 == pd.Timestamp(T0, tz="UTC") for run in runs.values())
    assert all(len(run.forecasts) == 10 for run in runs.values())


def test_prints_the_latest_observation_and_both_tables(data_dir, capsys):
    forecast.forecast(T0, window_days=3, methods=("persistence",), data_dir=data_dir)
    output = capsys.readouterr().out
    assert "Latest observation: 2007-01-10 12:00 UTC" in output
    assert "24h forecast (°C)" in output
    assert "Accuracy (°C)" in output
    assert "3/3" in output


def test_excluded_methods_are_left_out_in_the_given_order():
    assert forecast.selected_methods(METHODS, ()) == list(METHODS)
    expected = ["persistence", "ridge"]
    assert forecast.selected_methods(METHODS, ("climatology",)) == expected
    # Excluding a method that was not selected anyway is allowed.
    assert forecast.selected_methods(("ridge",), ("xgboost",)) == ["ridge"]


def test_runs_only_the_methods_not_excluded(data_dir):
    runs = forecast.forecast(
        T0,
        window_days=2,
        methods=METHODS,
        methods_excluded=("climatology",),
        data_dir=data_dir,
    )
    assert list(runs) == ["persistence", "ridge"]


def test_forecast_table_has_the_observations_and_one_column_per_method(runs, dataset):
    table = forecast.forecast_table(dataset, runs)
    t0 = pd.Timestamp(T0, tz="UTC")
    assert list(table.columns) == ["observed", *METHODS]
    pd.testing.assert_index_equal(table.index, forecast_times(t0))
    np.testing.assert_array_equal(
        table["observed"], dataset["temperature_raw"].reindex(forecast_times(t0))
    )
    np.testing.assert_array_equal(table["ridge"], runs["ridge"].forecast)


def test_accuracy_table_matches_the_scores(runs):
    table = forecast.accuracy_table(runs)
    for name, run in runs.items():
        assert table.at[name, "forecast_mae"] == scores(run.forecast_errors)["mae"]
        assert table.at[name, "evaluation_rmse"] == scores(run.errors)["rmse"]
        assert table.at[name, "forecasts"] == 10


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"present_time": "2007-01-10 12:30"}, "full hour"),
        ({"present_time": "2006-06-01 12:00"}, "too early"),
        ({"present_time": T0, "methods": ("ridge", "oracle")}, "Unknown methods"),
        ({"present_time": T0, "window_days": 0}, "at least one day"),
        ({"present_time": T0, "seed": -1}, "zero or positive"),
        ({"present_time": T0, "methods_excluded": ("oracle",)}, "Unknown methods"),
        (
            {"present_time": T0, "methods": ("ridge",), "methods_excluded": ("ridge",)},
            "No method is left",
        ),
    ],
)
def test_invalid_arguments_exit_with_a_message(data_dir, capsys, arguments, message):
    with pytest.raises(SystemExit) as exit_info:
        forecast.forecast(data_dir=data_dir, **arguments)
    assert exit_info.value.code == 1
    assert message in capsys.readouterr().out


def test_evaluation_series_joins_the_daily_forecasts(runs):
    run = runs["ridge"]
    series = forecast.evaluation_series(run)
    t0 = pd.Timestamp(T0, tz="UTC")
    # 10 issue days of 24 hours each, from t0 + 1h, without gaps or overlaps.
    pd.testing.assert_index_equal(
        series.index, pd.date_range(t0 + HOUR, periods=10 * 24, freq="h")
    )
    np.testing.assert_array_equal(series.iloc[:24], run.forecasts.iloc[0])
    np.testing.assert_array_equal(series.iloc[-24:], run.forecasts.iloc[-1])


def test_evaluation_series_leaves_skipped_issue_days_missing(runs):
    run = runs["ridge"]
    fourth_day = run.forecasts.index[3]
    skipped = dataclasses.replace(run, forecasts=run.forecasts.drop(index=fourth_day))
    series = forecast.evaluation_series(skipped)
    assert len(series) == 10 * 24
    assert series.iloc[3 * 24 : 4 * 24].isna().all()
    assert series.drop(series.index[3 * 24 : 4 * 24]).notna().all()


@pytest.mark.parametrize(("arguments", "seed"), [({}, 0), ({"seed": 7}, 7)])
def test_seed_reaches_the_methods_with_random_training(
    data_dir, monkeypatch, arguments, seed
):
    seeds = {}

    def record_seed(method, *args):
        seeds[method.name] = getattr(method, "seed", None)
        return run_at(Persistence(), *args)  # no slow training

    monkeypatch.setattr(forecast, "run_at", record_seed)
    forecast.forecast(T0, window_days=1, data_dir=data_dir, **arguments)
    assert seeds == {
        "persistence": None,
        "climatology": None,
        "ridge": None,
        "ar": None,
        "xgboost": seed,
        "lstm": seed,
    }


def test_plot_saves_both_plots_with_fixed_names(data_dir, tmp_path):
    plot_dir = tmp_path / "plots" / "nested"
    forecast.forecast(
        T0,
        window_days=3,
        methods=("persistence", "climatology"),
        data_dir=data_dir,
        plot=True,
        plot_dir=plot_dir,
    )
    assert sorted(path.name for path in plot_dir.iterdir()) == [
        "24h-daily-forecasts.png",
        "24h-forecast.png",
    ]
    for path in plot_dir.iterdir():
        assert path.read_bytes().startswith(b"\x89PNG")


def test_no_plots_without_the_flag(data_dir, tmp_path):
    forecast.forecast(
        T0,
        window_days=1,
        methods=("persistence",),
        data_dir=data_dir,
        plot_dir=tmp_path / "plots",
    )
    assert not (tmp_path / "plots").exists()
