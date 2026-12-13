import pandas as pd
import pytest

from conftest import synthetic_dataset
from ts_weather_forecasting import data, fetch_data


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset(start="2020-01-01", days=800)


@pytest.fixture(scope="module")
def data_dir(dataset, tmp_path_factory):
    """A data folder with a cached dataset, so that nothing is downloaded."""
    directory = tmp_path_factory.mktemp("data")
    dataset.to_parquet(data.dataset_path(directory))
    return directory


def test_plot_period_defaults_to_the_last_year(dataset):
    first, last = fetch_data.plot_period(dataset)
    assert last == dataset.index[-1]
    assert first == last - pd.DateOffset(years=1)


def test_plot_period_takes_start_and_end_as_utc(dataset):
    first, last = fetch_data.plot_period(dataset, "2020-03-01", "2020-04-01 12:00")
    assert first == pd.Timestamp("2020-03-01", tz="UTC")
    assert last == pd.Timestamp("2020-04-01 12:00", tz="UTC")


@pytest.mark.parametrize(
    ("start", "end"),
    [("2020-04-01", "2020-03-01"), ("2030-01-01", "2030-02-01")],
)
def test_plot_period_rejects_empty_periods(dataset, start, end):
    with pytest.raises(ValueError, match="plot period"):
        fetch_data.plot_period(dataset, start, end)


def test_plot_saves_both_plots_with_fixed_names(data_dir, tmp_path, capsys):
    plot_dir = tmp_path / "plots" / "nested"
    fetch_data.fetch_data(data_dir=data_dir, plot=True, plot_dir=plot_dir)
    assert sorted(path.name for path in plot_dir.iterdir()) == [
        "daily-mean-temperature.png",
        "temperature.png",
    ]
    for path in plot_dir.iterdir():
        assert path.read_bytes().startswith(b"\x89PNG")
    assert "Using cached dataset" in capsys.readouterr().out


def test_invalid_plot_period_exits_with_a_message(data_dir, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        fetch_data.fetch_data(
            data_dir=data_dir, plot=True, plot_dir=tmp_path, start="2030-01-01"
        )
    assert exit_info.value.code == 1
    assert "plot period is empty" in capsys.readouterr().err


def test_no_plots_without_the_flag(data_dir, tmp_path):
    fetch_data.fetch_data(data_dir=data_dir, plot_dir=tmp_path / "plots")
    assert not (tmp_path / "plots").exists()
