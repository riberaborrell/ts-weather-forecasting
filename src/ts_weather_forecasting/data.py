"""Download and clean the DWD hourly air temperature of station Regensburg (04104)."""

import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/observations_germany"
    "/climate/hourly/air_temperature"
)
STATION = "Regensburg (04104)"
RECENT_ZIP = "stundenwerte_TU_04104_akt.zip"
DATASET_NAME = "regensburg_hourly.parquet"

# Anchored to the repository (the package is installed in editable mode), so that
# the commands use the same folder from any working directory.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PLOT_DIR = DATA_DIR / "plots"

# DWD timestamps are continuously UTC from this date on (earlier months are in MEZ).
START = pd.Timestamp("2004-01-01", tz="UTC")
MAX_INTERPOLATED_GAP_HOURS = 3


def find_historical_zip_name() -> str:
    """Return the current historical zip name (its end date changes yearly)."""
    listing = requests.get(f"{BASE_URL}/historical/", timeout=60)
    listing.raise_for_status()
    match = re.search(r"stundenwerte_TU_04104_\d{8}_\d{8}_hist\.zip", listing.text)
    if match is None:
        raise RuntimeError("Historical zip of station 04104 not found in DWD listing.")
    return match.group()


def download(url: str, destination: Path, force: bool = False) -> Path:
    """Download `url` to `destination`, unless the file is already cached."""
    if destination.exists() and not force:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def read_product(zip_path: Path) -> pd.Series:
    """Read the hourly temperatures of a DWD zip, with `-999` turned into NaN."""
    with zipfile.ZipFile(zip_path) as archive:
        name = next(n for n in archive.namelist() if n.startswith("produkt_tu_stunde_"))
        with archive.open(name) as file:
            frame = pd.read_csv(
                file,
                sep=";",
                skipinitialspace=True,
                usecols=["MESS_DATUM", "TT_TU"],
                dtype={"MESS_DATUM": str},
                na_values=["-999"],
            )
    index = pd.to_datetime(frame["MESS_DATUM"], format="%Y%m%d%H", utc=True)
    return pd.Series(
        frame["TT_TU"].to_numpy(),
        index=pd.DatetimeIndex(index, name="time"),
        name="temperature_raw",
    )


def merge_sources(historical: pd.Series, recent: pd.Series) -> pd.Series:
    """Merge both files on a regular hourly UTC index starting at `START`.

    The historical file is quality-controlled, so it wins on the overlap; the recent
    file only supplies the dates after the historical file ends.
    """
    merged = pd.concat([historical, recent])
    merged = merged[~merged.index.duplicated(keep="first")].sort_index().loc[START:]
    hourly = pd.date_range(merged.index[0], merged.index[-1], freq="h", name="time")
    return merged.reindex(hourly)


def _gap_lengths(missing: pd.Series) -> pd.Series:
    """Length of the missing run each missing hour belongs to (0 elsewhere)."""
    run_id = (missing != missing.shift()).cumsum()
    return missing.groupby(run_id).transform("sum")


def build_dataset(raw: pd.Series) -> pd.DataFrame:
    """Add the gap-filled series and the `interpolated` flag to the raw series.

    Gaps of at most `MAX_INTERPOLATED_GAP_HOURS` are linearly interpolated; longer
    gaps stay missing. The filled values use data on both sides of a gap, so they must
    never be seen at a present time `t0` inside the gap (see `DataView`).
    """
    missing = raw.isna()
    short_gap = missing & (_gap_lengths(missing) <= MAX_INTERPOLATED_GAP_HOURS)
    filled = raw.interpolate(method="linear", limit_area="inside")
    interpolated = short_gap & filled.notna()
    return pd.DataFrame(
        {
            "temperature_raw": raw,
            "temperature": raw.where(~interpolated, filled),
            "interpolated": interpolated,
        }
    )


def gap_table(dataset: pd.DataFrame) -> pd.DataFrame:
    """One row per run of missing raw values: start, length in hours, whether filled."""
    missing = dataset["temperature_raw"].isna()
    run_id = (missing != missing.shift()).cumsum()[missing]
    hours = dataset.index.to_series()[missing].groupby(run_id)
    return pd.DataFrame(
        {
            "start": hours.min(),
            "hours": hours.size(),
            "interpolated": dataset["interpolated"][missing].groupby(run_id).all(),
        }
    ).reset_index(drop=True)


def report(dataset: pd.DataFrame) -> str:
    """Summarize the records, the period covered and the gaps."""
    gaps = gap_table(dataset)
    lines = [
        f"Records: {len(dataset)}",
        f"Period: {dataset.index[0]:%Y-%m-%d %H:%M} to "
        f"{dataset.index[-1]:%Y-%m-%d %H:%M} UTC",
        f"Missing raw hours: {int(dataset['temperature_raw'].isna().sum())}",
        f"Gaps: {len(gaps)} ({int(gaps['interpolated'].sum())} interpolated)",
    ]
    lines += [
        f"  {gap.start:%Y-%m-%d %H:%M}  {gap.hours:>3} h  "
        f"{'interpolated' if gap.interpolated else 'left missing'}"
        for gap in gaps.itertuples()
    ]
    return "\n".join(lines)


def dataset_path(data_dir: Path) -> Path:
    return data_dir / DATASET_NAME


def prepare_dataset(data_dir: Path, force: bool = False) -> pd.DataFrame:
    """Return the cleaned dataset, downloading and building it only if not cached."""
    path = dataset_path(data_dir)
    if path.exists() and not force:
        return pd.read_parquet(path)
    raw_dir = data_dir / "raw"
    historical_name = find_historical_zip_name()
    historical = download(
        f"{BASE_URL}/historical/{historical_name}", raw_dir / historical_name, force
    )
    recent = download(f"{BASE_URL}/recent/{RECENT_ZIP}", raw_dir / RECENT_ZIP, force)
    dataset = build_dataset(
        merge_sources(read_product(historical), read_product(recent))
    )
    dataset.to_parquet(path)
    return dataset
