"""Command line entry points."""

from pathlib import Path

import tyro

from ts_weather_forecasting import data


def fetch_data(data_dir: Path = Path("data"), force: bool = False) -> None:
    """Download the DWD data of Regensburg once and build the cleaned dataset.

    Args:
        data_dir: Folder for downloads and dataset.
        force: Download and rebuild even if cached.
    """
    cached = data.dataset_path(data_dir).exists() and not force
    dataset = data.prepare_dataset(data_dir, force)
    status = "Using cached" if cached else "Built"
    print(f"{status} dataset: {data.dataset_path(data_dir)}")
    print(data.report(dataset))


def fetch_data_main() -> None:
    tyro.cli(fetch_data)
