"""Download the DWD data of Regensburg once and build the cleaned dataset.

Run with `python -m ts_weather_forecasting.fetch_data` from the repository root.
"""

import sys
from pathlib import Path

import matplotlib
import pandas as pd
import tyro

from ts_weather_forecasting import data
from ts_weather_forecasting.core import to_utc
from ts_weather_forecasting.data import STATION

TEMPERATURE_COLOR = "#1f1f1f"
BAND_COLOR = "#257de0"


def plot_period(
    dataset: pd.DataFrame, start: str | None = None, end: str | None = None
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The period of the hourly plot: by default the last year of the dataset.

    Raises:
        ValueError: If the period is empty or does not overlap the dataset.
    """
    last = to_utc(end) if end is not None else dataset.index[-1]
    first = to_utc(start) if start is not None else last - pd.DateOffset(years=1)
    if first >= last:
        raise ValueError(f"The plot period is empty: {first} is not before {last}.")
    if dataset.loc[first:last].empty:
        raise ValueError(
            f"The plot period {first} to {last} does not overlap the dataset "
            f"({dataset.index[0]} to {dataset.index[-1]})."
        )
    return first, last


def _style(axes, title: str) -> None:
    axes.set_title(title, loc="left", fontsize=12)
    axes.set_ylabel("temperature (°C)")
    axes.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axes.spines[["top", "right"]].set_visible(False)


def plot_temperature(
    dataset: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp, path: Path
) -> None:
    """Save a PNG of the hourly raw temperature between `first` and `last`."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    temperature = dataset["temperature_raw"].loc[first:last]
    figure, axes = plt.subplots(figsize=(12, 5), layout="constrained")
    axes.plot(temperature.index, temperature, color=TEMPERATURE_COLOR, linewidth=0.6)
    _style(
        axes,
        f"{STATION}: hourly temperature, {temperature.index[0]:%Y-%m-%d} to "
        f"{temperature.index[-1]:%Y-%m-%d} UTC",
    )
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_daily_mean_temperature(dataset: pd.DataFrame, path: Path) -> None:
    """Save a PNG of the daily mean temperature, with the daily min-max band."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Days without any observation stay missing, so long gaps show as breaks.
    daily = dataset["temperature_raw"].resample("D").agg(["mean", "min", "max"])
    figure, axes = plt.subplots(figsize=(12, 5), layout="constrained")
    axes.fill_between(
        daily.index,
        daily["min"],
        daily["max"],
        color=BAND_COLOR,
        alpha=0.45,
        linewidth=0,
        label="daily min to max",
    )
    axes.plot(
        daily.index,
        daily["mean"],
        color=TEMPERATURE_COLOR,
        linewidth=0.5,
        label="daily mean",
    )
    _style(
        axes,
        f"{STATION}: daily mean temperature, {daily.index[0]:%Y-%m-%d} to "
        f"{daily.index[-1]:%Y-%m-%d}",
    )
    axes.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def fetch_data(
    data_dir: Path = Path("data"),
    force: bool = False,
    plot: bool = False,
    plot_dir: Path = Path("data/plots"),
    start: str | None = None,
    end: str | None = None,
) -> None:
    """Download the DWD data of Regensburg once and build the cleaned dataset.

    Args:
        data_dir: Folder for downloads and dataset.
        force: Download and rebuild even if cached.
        plot: Save the plots `temperature.png` (hourly, from `start` to `end`) and
            `daily-mean-temperature.png` (daily mean and min-max band, whole record).
        plot_dir: Folder of the plots, created if missing.
        start: Start of the hourly plot in UTC, e.g. "2025-01-01" (default: one
            year before `end`).
        end: End of the hourly plot in UTC (default: the last observation).
    """
    cached = data.dataset_path(data_dir).exists() and not force
    dataset = data.prepare_dataset(data_dir, force)
    status = "Using cached" if cached else "Built"
    print(f"{status} dataset: {data.dataset_path(data_dir)}")
    print(data.report(dataset))
    if not plot:
        return
    try:
        first, last = plot_period(dataset, start, end)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_temperature(dataset, first, last, plot_dir / "temperature.png")
    plot_daily_mean_temperature(dataset, plot_dir / "daily-mean-temperature.png")
    print(f"Plots saved in {plot_dir}: temperature.png, daily-mean-temperature.png")


if __name__ == "__main__":
    tyro.cli(fetch_data, prog="python -m ts_weather_forecasting.fetch_data")
