"""Forecast at a present time: train every method, forecast 24h, score the forecasts.

Run with `python -m ts_weather_forecasting.forecast --present-time "2025-03-14 12:00"`
from the repository root; `--help` lists the options.
"""

import time
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import matplotlib
import numpy as np
import pandas as pd
import tyro
from rich.console import Console
from rich.table import Table

from ts_weather_forecasting import data
from ts_weather_forecasting.core import (
    EVALUATION_DAYS,
    HORIZON,
    HOUR,
    DataView,
    Run,
    check_t0,
    forecast_times,
    latest_observation,
    run_at,
    scores,
)
from ts_weather_forecasting.methods import METHODS

STATION = "Regensburg (04104)"
TIME_FORMAT = "%Y-%m-%d %H:%M"
# Hours of observations shown before the present time in the plots.
PLOT_HISTORY_HOURS = 48
# Categorical colors in registry order (validated for color-vision deficiencies);
# a fixed slot per method keeps its color when other methods are left out.
METHOD_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
OBSERVED_COLOR = "#1f1f1f"


def run_methods(
    dataset: pd.DataFrame,
    t0: pd.Timestamp,
    names: Sequence[str],
    window_days: int,
    console: Console,
) -> dict[str, Run]:
    """Train each method at `t0`, forecast, and evaluate it, reporting progress."""
    runs = {}
    for name in names:
        with console.status(f"Training {name} on the data up to {t0:{TIME_FORMAT}}"):
            start = time.perf_counter()
            runs[name] = run_at(METHODS[name](), dataset, t0, window_days)
            total = time.perf_counter() - start
        fit = runs[name].fit_seconds
        console.print(
            f"  [green]✓[/green] {name}: trained in {fit:.1f} s, "
            f"evaluated in {total - fit:.1f} s"
        )
    return runs


def forecast_table(dataset: pd.DataFrame, runs: dict[str, Run]) -> pd.DataFrame:
    """The 24h forecast of each method next to the raw observations."""
    t0 = next(iter(runs.values())).t0
    times = forecast_times(t0)
    observed = dataset["temperature_raw"].reindex(times).rename("observed")
    return pd.concat([observed, *(run.forecast for run in runs.values())], axis=1)


def accuracy_table(runs: dict[str, Run]) -> pd.DataFrame:
    """MAE and RMSE of the forecast at `t0` and over the evaluation, per method."""
    rows = {}
    for name, run in runs.items():
        at_t0, after = scores(run.forecast_errors), scores(run.errors)
        rows[name] = {
            "forecast_mae": at_t0["mae"],
            "forecast_rmse": at_t0["rmse"],
            "evaluation_mae": after["mae"],
            "evaluation_rmse": after["rmse"],
            "forecasts": after["forecasts"],
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _celsius(value: float) -> str:
    return "–" if np.isnan(value) else f"{value:.1f}"


def _print_forecast(console: Console, table: pd.DataFrame) -> None:
    output = Table(title="24h forecast (°C)", title_justify="left")
    output.add_column("time (UTC)")
    for column in table.columns:
        output.add_column(column, justify="right")
    for time_, row in table.iterrows():
        output.add_row(f"{time_:{TIME_FORMAT}}", *map(_celsius, row))
    console.print(output)


def _print_accuracy(
    console: Console, table: pd.DataFrame, t0: pd.Timestamp, window_days: int
) -> None:
    output = Table(title="Accuracy (°C)", title_justify="left")
    output.add_column("method")
    columns = {
        "forecast_mae": "this forecast\nMAE",
        "forecast_rmse": "\nRMSE",
        "evaluation_mae": f"{window_days} days after t0\nMAE",
        "evaluation_rmse": "\nRMSE",
    }
    for header in columns.values():
        output.add_column(header, justify="right")
    output.add_column("\nforecasts", justify="right")
    best = table[list(columns)].min()
    for name, row in table.iterrows():
        cells = [
            f"[bold]{row[key]:.2f}[/bold]"
            if row[key] == best[key]
            else f"{row[key]:.2f}"
            for key in columns
        ]
        output.add_row(name, *cells, f"{row['forecasts']:.0f}/{window_days}")
    console.print(output)
    console.print(
        f"The evaluation issues a 24h forecast every day at {t0:%H:%M} UTC "
        f"over the {window_days} days after t0, with the models trained at t0; days "
        "without an observation at the issue time are skipped. Best scores in bold."
    )


def evaluation_series(run: Run) -> pd.Series:
    """The daily forecasts of the evaluation joined into one hourly series.

    The forecasts are issued 24h apart and each covers the next 24 hours, so they
    follow each other without overlap. Hours of skipped issue days are missing.
    """
    values = pd.Series(
        run.forecasts.to_numpy().ravel(),
        index=pd.DatetimeIndex(
            np.concatenate([forecast_times(time) for time in run.forecasts.index])
        ),
    )
    last = run.forecasts.index[-1] + HORIZON * HOUR
    return values.reindex(pd.date_range(run.t0 + HOUR, last, freq="h"))


def _save_plot(
    observed: pd.Series,
    forecasts: dict[str, pd.Series],
    t0: pd.Timestamp,
    title: str,
    path: Path,
    linewidth: float,
    date_format: str = "%d %b\n%H:%M",
    ticks: pd.DatetimeIndex | None = None,
) -> None:
    """Draw the observations and one line per method, mark `t0`, and save a PNG."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter

    figure, axes = plt.subplots(figsize=(12, 5), layout="constrained")
    axes.plot(
        observed.index,
        observed,
        color=OBSERVED_COLOR,
        linewidth=linewidth,
        label="observed",
    )
    for name, values in forecasts.items():
        axes.plot(
            values.index,
            values,
            color=METHOD_COLORS[list(METHODS).index(name) % len(METHOD_COLORS)],
            linewidth=linewidth,
            label=name,
        )
    axes.axvline(t0, color="#9c9c9c", linewidth=1, linestyle="--")
    axes.annotate(
        "present time",
        (t0, 1),
        xycoords=("data", "axes fraction"),
        xytext=(4, -4),
        textcoords="offset points",
        va="top",
        color="#5f5f5f",
        fontsize=9,
    )
    axes.set_title(title, loc="left", fontsize=12)
    axes.set_ylabel("temperature (°C)")
    if ticks is not None:
        axes.set_xticks(ticks)
    axes.xaxis.set_major_formatter(DateFormatter(date_format, tz="UTC"))
    axes.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_forecast(
    dataset: pd.DataFrame, table: pd.DataFrame, t0: pd.Timestamp, path: Path
) -> None:
    """Save a PNG of the observations around `t0` and the forecast of each method."""
    observed = dataset["temperature_raw"].loc[
        t0 - PLOT_HISTORY_HOURS * HOUR : table.index[-1]
    ]
    forecasts = {name: table[name] for name in table.columns.drop("observed")}
    title = f"{STATION}: 24h forecasts at {t0:{TIME_FORMAT}} UTC"
    _save_plot(observed, forecasts, t0, title, path, linewidth=2)


def plot_evaluation(
    dataset: pd.DataFrame, runs: dict[str, Run], window_days: int, path: Path
) -> None:
    """Save a PNG of the daily forecasts of each method over the evaluation window."""
    forecasts = {name: evaluation_series(run) for name, run in runs.items()}
    first = next(iter(forecasts.values()))
    t0 = first.index[0] - HOUR
    observed = dataset["temperature_raw"].loc[
        t0 - PLOT_HISTORY_HOURS * HOUR : first.index[-1]
    ]
    title = (
        f"{STATION}: 24h forecasts issued daily at {t0:%H:%M} UTC over the "
        f"{window_days} days after {t0:{TIME_FORMAT}} UTC, models trained at t0"
    )
    # Evenly spaced midnights: automatic ticks restart at each month and crowd there.
    ticks = pd.date_range(observed.index[0].ceil("D"), observed.index[-1], freq="3D")
    _save_plot(
        observed, forecasts, t0, title, path, 1.2, date_format="%d %b", ticks=ticks
    )


def selected_methods(methods: Sequence[str], excluded: Sequence[str]) -> list[str]:
    """The methods to run: `methods` without `excluded`, in the order of `methods`.

    Raises:
        ValueError: if a name is not in the registry or no method is left.
    """
    unknown = [name for name in (*methods, *excluded) if name not in METHODS]
    if unknown:
        raise ValueError(f"Unknown methods {unknown}; choose from {list(METHODS)}.")
    selected = [name for name in methods if name not in excluded]
    if not selected:
        raise ValueError("No method is left to run after the exclusions.")
    return selected


def _exit_with(console: Console, error: ValueError) -> NoReturn:
    console.print(f"[red]{error}[/red]")
    raise SystemExit(1) from error


def forecast(
    present_time: str,
    window_days: int = EVALUATION_DAYS,
    methods: tuple[str, ...] = tuple(METHODS),
    methods_excluded: tuple[str, ...] = (),
    data_dir: Path = Path("data"),
    plot: bool = False,
    plot_dir: Path = Path("data/plots"),
) -> dict[str, Run]:
    """Train every method at the present time, forecast 24h, and score the forecasts.

    Every method is trained from scratch on the observations up to the present time
    only. Its forecast is scored against what was observed afterwards, and it is
    evaluated on daily forecasts over the following days, without retraining.

    Args:
        present_time: Present time t0 in UTC, e.g. "2025-03-14 12:00". It must be on
            a full hour and have a real observation.
        window_days: Days after t0 of the evaluation.
        methods: Methods to run, in the order of the output columns.
        methods_excluded: Methods to leave out of `methods`.
        data_dir: Folder of the dataset (built by `fetch_data` if missing).
        plot: Save the plots `forecast.png` (the 24h forecast at t0) and
            `evaluation.png` (the daily forecasts over the evaluation window).
        plot_dir: Folder of the plots, created if missing.

    Returns:
        The run of each method.
    """
    console = Console()
    try:
        names = selected_methods(methods, methods_excluded)
        if window_days < 1:
            raise ValueError("The evaluation needs at least one day.")
    except ValueError as error:
        _exit_with(console, error)
    dataset = data.prepare_dataset(data_dir)
    try:
        t0 = check_t0(dataset, present_time, window_days)
    except ValueError as error:
        _exit_with(console, error)

    latest_time, latest_value = latest_observation(DataView.at(dataset, t0))
    first = dataset["temperature_raw"].first_valid_index()
    console.print(
        f"Station: {STATION}    Present time: {t0:{TIME_FORMAT}} UTC\n"
        f"Latest observation: {latest_time:{TIME_FORMAT}} UTC   {latest_value:.1f} °C\n"
        f"Training data: {first:{TIME_FORMAT}} to {t0:{TIME_FORMAT}} UTC "
        "(every method trained from scratch)\n"
    )
    runs = run_methods(dataset, t0, names, window_days, console)
    console.print()
    table = forecast_table(dataset, runs)
    _print_forecast(console, table)
    console.print()
    _print_accuracy(console, accuracy_table(runs), t0, window_days)
    if plot:
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_forecast(dataset, table, t0, plot_dir / "forecast.png")
        plot_evaluation(dataset, runs, window_days, plot_dir / "evaluation.png")
        console.print(f"Plots saved in {plot_dir}: forecast.png, evaluation.png")
    return runs


if __name__ == "__main__":
    tyro.cli(forecast, prog="python -m ts_weather_forecasting.forecast")
