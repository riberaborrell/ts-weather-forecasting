"""Train and evaluate every method at a fixed set of present times.

At each present time `t0`, each method is trained from scratch on the data up to
`t0` and evaluated on the 30 days after `t0` (see `core.run_at`). The scores are
pooled over all present times, giving typical scores for the README.

Run with `python -m ts_weather_forecasting.evaluate`.
"""

from pathlib import Path

import pandas as pd
import tyro
from rich.console import Console
from rich.table import Table

from ts_weather_forecasting import data
from ts_weather_forecasting.core import (
    EARLIEST_T0,
    is_real_observation,
    latest_t0,
    run_at,
    scores,
)
from ts_weather_forecasting.data import DATA_DIR
from ts_weather_forecasting.forecast import selected_methods
from ts_weather_forecasting.methods import METHODS


def present_times(
    dataset: pd.DataFrame, step_months: int = 3, hour: int = 12
) -> pd.DatetimeIndex:
    """Present times on the first day of every `step_months` months, at `hour` UTC.

    Times without a real observation are left out.
    """
    latest = latest_t0(dataset)
    months = pd.date_range(EARLIEST_T0, latest, freq=f"{step_months}MS")
    times = months + pd.Timedelta(hours=hour)
    return pd.DatetimeIndex(
        [t for t in times if t <= latest and is_real_observation(dataset, t)]
    )


def evaluate(
    data_dir: Path = DATA_DIR,
    step_months: int = 3,
    methods_excluded: tuple[str, ...] = ("lstm",),
    output: Path = DATA_DIR / "evaluation.csv",
) -> pd.DataFrame:
    """Run the methods at every present time and print the pooled scores.

    Args:
        data_dir: Folder of the dataset (built as by `fetch_data` if missing).
        step_months: Months between consecutive present times; a larger step is
            faster.
        methods_excluded: Methods to leave out. The LSTM is left out by default, as it
            takes about 80 min longer; pass the option without values to run every
            method.
        output: CSV file for the scores of every run, overwritten by a new run.

    Returns:
        One row per (method, present time) with the scores of the forecast at `t0`
        and of the evaluation after `t0`.
    """
    console = Console()
    dataset = data.prepare_dataset(data_dir)
    times = present_times(dataset, step_months)
    console.print(
        f"{len(times)} present times from {times[0]:%Y-%m-%d %H:%M} "
        f"to {times[-1]:%Y-%m-%d %H:%M} UTC"
    )
    rows, pooled = [], {}
    for name in selected_methods(tuple(METHODS), methods_excluded):
        with console.status(f"Running {name}"):
            runs = [run_at(METHODS[name](), dataset, t0) for t0 in times]
        rows += [
            {
                "method": name,
                "t0": run.t0,
                "fit_seconds": run.fit_seconds,
                **{f"forecast_{k}": v for k, v in scores(run.forecast_errors).items()},
                **{f"evaluation_{k}": v for k, v in scores(run.errors).items()},
            }
            for run in runs
        ]
        pooled[name] = {
            "forecast": scores(pd.concat([run.forecast_errors for run in runs])),
            "evaluation": scores(pd.concat([run.errors for run in runs])),
            "fit_seconds": sum(run.fit_seconds for run in runs) / len(runs),
        }

    table = Table(title="Pooled over all present times, °C")
    for column in [
        "method",
        "forecast at t0 MAE",
        "RMSE",
        "30 days after t0 MAE",
        "RMSE",
        "fit s",
    ]:
        table.add_column(column, justify="left" if column == "method" else "right")
    for name, result in pooled.items():
        table.add_row(
            name,
            f"{result['forecast']['mae']:.3f}",
            f"{result['forecast']['rmse']:.3f}",
            f"{result['evaluation']['mae']:.3f}",
            f"{result['evaluation']['rmse']:.3f}",
            f"{result['fit_seconds']:.3f}",
        )
    console.print(table)

    results = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    console.print(f"Scores of every run saved in {output}")
    return results


if __name__ == "__main__":
    tyro.cli(evaluate, prog="python -m ts_weather_forecasting.evaluate")
