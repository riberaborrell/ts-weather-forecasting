import inspect
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ts_weather_forecasting import data, evaluate, fetch_data, forecast

HEADER = "STATIONS_ID;MESS_DATUM;QN_9;TT_TU;RF_TU;eor"


def make_zip(path: Path, rows: dict[str, float]) -> Path:
    """Write a zip with a DWD-style product file (padded values, `-999` for missing)."""
    lines = [HEADER] + [
        f"       4104;{stamp};    3;{value:6.1f};  90.0;eor"
        for stamp, value in rows.items()
    ]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("produkt_tu_stunde_test_04104.txt", "\n".join(lines) + "\n")
        archive.writestr("Metadaten_Geographie_04104.txt", "ignored")
    return path


def hourly(values: list[float], start: str = "2010-01-01") -> pd.Series:
    index = pd.date_range(start, periods=len(values), freq="h", tz="UTC", name="time")
    return pd.Series(values, index=index, name="temperature_raw", dtype=float)


def test_read_product_parses_utc_and_missing_marker(tmp_path):
    path = make_zip(
        tmp_path / "a.zip", {"2020010100": 1.5, "2020010101": -999, "2020010102": -2.0}
    )
    series = data.read_product(path)
    assert str(series.index.tz) == "UTC"
    assert series.index[0] == pd.Timestamp("2020-01-01 00:00", tz="UTC")
    assert series.tolist()[0] == 1.5
    assert np.isnan(series.iloc[1])


def test_merge_sources_historical_wins_and_cuts_at_start(tmp_path):
    historical = data.read_product(
        make_zip(
            tmp_path / "h.zip",
            {
                "2003123122": 9.0,
                "2003123123": 9.0,
                "2004010100": 1.0,
                "2004010101": 2.0,
                "2004010102": 3.0,
            },
        )
    )
    recent = data.read_product(
        make_zip(
            tmp_path / "r.zip",
            {"2004010102": 99.0, "2004010103": 4.0, "2004010104": 5.0},
        )
    )
    merged = data.merge_sources(historical, recent)
    assert merged.index[0] == data.START
    assert merged.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_merge_sources_makes_regular_hourly_index(tmp_path):
    historical = data.read_product(
        make_zip(tmp_path / "h.zip", {"2004010100": 1.0, "2004010103": 4.0})
    )
    recent = data.read_product(make_zip(tmp_path / "r.zip", {"2004010104": 5.0}))
    merged = data.merge_sources(historical, recent)
    assert len(merged) == 5
    assert merged.isna().tolist() == [False, True, True, False, False]


def test_build_dataset_interpolates_only_short_gaps():
    nan = np.nan
    raw = hourly([0.0, nan, nan, nan, 4.0, 10.0, nan, nan, nan, nan, 15.0])
    dataset = data.build_dataset(raw)
    assert dataset["temperature"].iloc[:5].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert dataset["interpolated"].iloc[:5].tolist() == [False, True, True, True, False]
    assert dataset["temperature"].iloc[6:10].isna().all()
    assert not dataset["interpolated"].iloc[5:].any()
    pd.testing.assert_series_equal(dataset["temperature_raw"], raw)


def test_build_dataset_never_extrapolates_at_the_edges():
    nan = np.nan
    dataset = data.build_dataset(hourly([nan, 1.0, nan, 3.0, nan]))
    assert dataset["temperature"].isna().tolist() == [True, False, False, False, True]
    assert dataset["interpolated"].tolist() == [False, False, True, False, False]


def test_gap_table_and_report():
    nan = np.nan
    dataset = data.build_dataset(hourly([0.0, nan, 2.0, nan, nan, nan, nan, 7.0]))
    gaps = data.gap_table(dataset)
    assert gaps["hours"].tolist() == [1, 4]
    assert gaps["interpolated"].tolist() == [True, False]
    text = data.report(dataset)
    assert "Records: 8" in text
    assert "Gaps: 2 (1 interpolated)" in text


def test_prepare_dataset_downloads_once(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_download(url: str, destination: Path, force: bool = False) -> Path:
        calls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        rows = {"2004010100": 1.0, "2004010101": -999, "2004010102": 3.0}
        return make_zip(destination, rows)

    monkeypatch.setattr(data, "download", fake_download)
    monkeypatch.setattr(data, "find_historical_zip_name", lambda: "hist.zip")

    first = data.prepare_dataset(tmp_path)
    assert len(calls) == 2
    assert first["temperature"].tolist() == [1.0, 2.0, 3.0]

    second = data.prepare_dataset(tmp_path)
    assert len(calls) == 2
    pd.testing.assert_frame_equal(first, second, check_freq=False)

    data.prepare_dataset(tmp_path, force=True)
    assert len(calls) == 4


def test_download_skips_cached_file(tmp_path, monkeypatch):
    destination = tmp_path / "x.zip"
    destination.write_bytes(b"cached")
    monkeypatch.setattr(
        data.requests, "get", lambda *a, **k: pytest.fail("no request expected")
    )
    assert (
        data.download("http://example.invalid/x.zip", destination).read_bytes()
        == b"cached"
    )


@pytest.mark.parametrize(
    ("command", "parameter", "expected"),
    [
        (fetch_data.fetch_data, "data_dir", "data"),
        (fetch_data.fetch_data, "plot_dir", "data/plots"),
        (forecast.forecast, "data_dir", "data"),
        (forecast.forecast, "plot_dir", "data/plots"),
        (evaluate.evaluate, "data_dir", "data"),
        (evaluate.evaluate, "output", "data/evaluation.csv"),
    ],
)
def test_default_paths_do_not_depend_on_the_working_directory(
    command, parameter, expected
):
    repository = Path(__file__).resolve().parents[1]
    default = inspect.signature(command).parameters[parameter].default
    assert default == repository / expected
