# Time Series Weather Forecasting (ts-weather-forecasting)

## Summary
Short-term **temperature forecasting** for Regensburg, Germany. Given hourly air-temperature records from the DWD station Regensburg (04104) and a configurable *present time* `t0`, every method is trained from scratch on the data up to `t0`. The tool prints 
1. the latest observation and the **24h-ahead forecast** of each method, 
2. the **accuracy** of that forecast, 
3. and the accuracy of the 24h forecasts it issues once a day over the 30 days after `t0` (to judge each method on more than one forecast) 

Training and forecasting only ever use data up to `t0`, so any past `t0` can be replayed without look-ahead leakage.

## Methods

At a present time `t0` the methods are trained on the data up to `t0`. Then each one issues a 24h forecast every day for the 30 days after `t0`, without retraining, and is scored against the observations.

Example at `t0` = 2023-01-01 12:00 UTC, in °C:

| Method | MAE at `t0` | RMSE at `t0` | MAE 30 days after `t0` | RMSE 30 days after `t0` |
|---|---|---|---|---|
| Persistence | 1.38 | 1.51 | 1.92 | 2.56 |
| Climatology | 6.54 | 6.76 | 3.24 | 4.21 |
| Autoregressive | 0.92 | 1.14 | 1.51 | 2.15 |
| Ridge regression | 0.70 | 0.85 | 1.50 | 2.17 |
| XGBoost | **0.62** | **0.76** | **1.42** | **1.97** |
| LSTM | 0.67 | 0.86 | 1.44 | 2.04 |

<sub>Reproduced by `python -m ts_weather_forecasting.forecast --present-time "2023-01-01 12:00"`. "At `t0`" scores the 24 hours of the forecast issued at `t0`; "30 days after `t0`" scores the 30 daily 24h forecasts (720 hours). New Year's Day 2023 was far warmer than usual, hence the poor climatology.</sub>

Both scores compare each forecast hour `ŷ` with the observation `y` over the `n` scored hours:
- **Mean absolute error (MAE)** `= (1/n) Σ |ŷ − y|`: the typical error, in °C.
- **Root mean squared error (RMSE)** `= √((1/n) Σ (ŷ − y)²)`: also in °C, but large errors weigh more, so RMSE ≥ MAE, and a large gap between them means a few large misses.

All hyperparameters are fixed in the code; nothing is tuned per `t0`.

#### Persistence Baseline
The forecast for `t0 + h` is the observation at `t0 + h − 24h` (24 hours earlier).

#### Climatology Baseline
The forecast for `t0 + h` is the mean of the training years for each day of year and hour, smoothed over 31 days (previous 15 days + next 15 days). For further details in how it is built, and where the method comes from, see [CLIMATOLOGY.md](docs/CLIMATOLOGY.md).

#### Autoregressive Model
A linear AR model (scikit-learn `LinearRegression`) on the anomaly `temperature − climatology`, iterated hour by hour to build the 24h forecast; the climatology is added back. Details in [AUTOREGRESSIVE.md](docs/AUTOREGRESSIVE.md).
- Lags: 1, 2, 3, 24 and 48h
- Training data: the last 2 years before `t0` for the AR coefficients, all data up to `t0` for the climatology

#### Ridge Regression
One linear model per lead time (24 models), each a scikit-learn pipeline of `StandardScaler` and `Ridge`, on features shared with XGBoost (`features.py`). Details in [RIDGE.md](docs/RIDGE.md).
- Regularization strength: `alpha = 10`
- Features: lags 0–47h and 168h; 6h and 24h rolling mean and standard deviation; sin/cos of the target hour and day of year; climatology at the target time and anomaly at `t0`; observation 24h and 168h before the target time
- Training data: all issue times up to `t0` that are real observations, without rows touching a long gap

#### XGBoost
A single gradient-boosted tree model covers all 24 lead times, with the lead as a feature (one training row per issue time and lead), on the ridge features. The number of trees comes from early stopping on the last 60 days before `t0`; the final model is then trained with that number of trees on all data up to `t0`. Details in [XGBOOST.md](docs/XGBOOST.md).
- `xgb.train` native API, `tree_method = "hist"`, squared-error objective, MAE as early-stopping metric
- Learning rate 0.05, maximum depth 8, minimum child weight 10, subsample 0.8, column sample 0.8, `lambda = 1`
- At most 2000 trees, early stopping after 50 rounds without improvement
- Training data: a random 25% of the issue times per lead (about 1.1M rows at the latest `t0`), seed 0

#### LSTM
A recurrent network (PyTorch `nn.LSTM`) reads the 168 hours up to the issue time and a dense layer maps its last state to the anomalies of the next 24 hours, all at once; the climatology is added back. Details in [LSTM.md](docs/LSTM.md).
- One layer of 32 hidden units; inputs per hour: the anomaly from the climatology divided by its standard deviation, and sin/cos of the hour and day of year
- Adam, learning rate 1e-3, batches of 256 windows, mean squared error, seed 0, one CPU thread
- Training data: a window every 2 hours from the 5 years before `t0 − 60 days`; climatology and scaling fitted on the same period
- Early stopping on the last 60 days before `t0`: at most 50 epochs, patience 3, weights of the best epoch kept, no refit

## Quickstart

```
make develop                                  # creates venv/ and installs the package with test extras
source venv/bin/activate                      # or call venv/bin/python instead of python below
python -m ts_weather_forecasting.fetch_data   # downloads the DWD data once and builds data/regensburg_hourly.parquet
python -m ts_weather_forecasting.forecast --present-time "2025-03-14 12:00"
make tests
```

The three commands are modules of the package, `fetch_data`, `forecast` and `evaluate`, run with `python -m` from the repository root (where the `data/` folder is) with the Python of the virtual environment; `--help` lists the options of each.

## Usage

### Fetch Data

`python -m ts_weather_forecasting.fetch_data` downloads the hourly air temperature of Regensburg from DWD Open Data (the historical and the recent file) into `data/raw/`, merges and cleans them, and saves the dataset as `data/regensburg_hourly.parquet`. It then prints a short report: the number of records, the period covered, and the gaps in the raw observations (gaps of up to 3h are interpolated, longer ones are left missing). The other commands build the dataset the same way if it is missing.

The download happens only once: a second run uses the cached dataset.

```
$ python -m ts_weather_forecasting.fetch_data

Using cached dataset: data/regensburg_hourly.parquet
Records: 201144
Period: 2004-01-01 00:00 to 2026-12-11 23:00 UTC
Missing raw hours: 168
Gaps: 10 (3 interpolated)
  2013-06-30 00:00    4 h  left missing
  2014-11-04 09:00    5 h  left missing
  ...
  2025-10-07 09:00    3 h  interpolated
```

Options:
- `--force`: download and rebuild the dataset even if it is cached, e.g. to get the latest observations
- `--data-dir`: folder for the downloads and the dataset (default `data/`)
- `--plot`: save two plots in the plot folder, `temperature.png` (the hourly temperature from `--start` to `--end`) and `daily-mean-temperature.png` (the daily mean temperature with the daily minimum-to-maximum band, over the whole record)
- `--plot-dir`: folder of the plots (default `data/plots/`, created if missing); the file names are fixed, so a new run overwrites them
- `--start`, `--end`: period of the hourly plot, read as UTC (default: the last year of the dataset)

### Forecast at a present time

`python -m ts_weather_forecasting.forecast --present-time <t0>` trains every method from scratch on the observations up to `t0`, then prints the latest observation, the 24h forecast of each method next to what was observed, and the accuracy of that forecast. To score each method on more than one forecast, it then repeats the 24h forecast once a day at the hour of `t0` over the next 30 days, each time from the observations up to that day, with the models trained at `t0` (no retraining), and prints the accuracy over these 30 forecasts. Every forecast is 24h ahead; nothing is forecast 30 days ahead. It takes about 1.5 min, most of it for the LSTM (about 55 s) and XGBoost (about 35 s); `--methods-excluded lstm` brings it down to about 40 s.

A present time `t0` is read as UTC. It must be on a full hour and have a real observation (not missing or interpolated), and lie between 2007-01-01 and 30 days before the last observation; otherwise the command stops with the reason.

```
$ python -m ts_weather_forecasting.forecast --present-time "2025-03-14 12:00"

Station: Regensburg (04104)    Present time: 2025-03-14 12:00 UTC
Latest observation: 2025-03-14 12:00 UTC   6.6 °C
Training data: 2004-01-01 00:00 to 2025-03-14 12:00 UTC (every method trained from scratch)

  ✓ persistence: trained in 0.0 s, evaluated in 0.1 s
  ✓ climatology: trained in 0.0 s, evaluated in 0.0 s
  ✓ ridge: trained in 2.8 s, evaluated in 0.5 s
  ✓ ar: trained in 0.0 s, evaluated in 0.0 s
  ✓ xgboost: trained in 33.9 s, evaluated in 0.2 s
  ✓ lstm: trained in 56.4 s, evaluated in 0.0 s

24h forecast (°C)
┏━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━┳━━━━━┳━━━━━━━━━┳━━━━━━┓
┃ time (UTC)       ┃ observed ┃ persistence ┃ climatology ┃ ridge ┃  ar ┃ xgboost ┃ lstm ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━╇━━━━━╇━━━━━━━━━╇━━━━━━┩
│ 2025-03-14 13:00 │      7.1 │         6.7 │         8.9 │   7.2 │ 7.3 │     6.8 │  6.8 │
│ 2025-03-14 14:00 │      5.9 │         6.8 │         9.2 │   7.7 │ 7.8 │     6.9 │  7.1 │
│ 2025-03-14 15:00 │      6.0 │         6.7 │         9.1 │   7.8 │ 7.7 │     6.8 │  7.2 │
│ ...              │          │             │             │       │     │         │      │
│ 2025-03-15 12:00 │      6.3 │         6.6 │         8.5 │   7.4 │ 8.9 │     7.3 │  7.9 │
└──────────────────┴──────────┴─────────────┴─────────────┴───────┴─────┴─────────┴──────┘

Accuracy (°C)
┏━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━┓
┃             ┃ this forecast ┃      ┃ 30 days after t0 ┃      ┃           ┃
┃ method      ┃           MAE ┃ RMSE ┃              MAE ┃ RMSE ┃ forecasts ┃
┡━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━┩
│ persistence │          0.71 │ 0.87 │             2.54 │ 3.19 │     30/30 │
│ climatology │          1.66 │ 1.90 │             2.89 │ 3.55 │     30/30 │
│ ridge       │          1.19 │ 1.39 │             1.77 │ 2.31 │     30/30 │
│ ar          │          1.36 │ 1.58 │             1.98 │ 2.55 │     30/30 │
│ xgboost     │          0.82 │ 0.99 │             1.80 │ 2.39 │     30/30 │
│ lstm        │          0.99 │ 1.17 │             1.79 │ 2.34 │     30/30 │
└─────────────┴───────────────┴──────┴──────────────────┴──────┴───────────┘
```

Options:
- `--window-days N`: length of the evaluation after `t0` (default 30)
- `--methods ridge xgboost`: run only these methods (default: all, in the order of the registry)
- `--methods-excluded xgboost`: leave these methods out (e.g. the slowest), combined with `--methods` if both are given
- `--plot`: save two plots in the plot folder, `24h-forecast.png` (the 48h observed before `t0`, the 24h forecast of each method and the observations over it) and `evaluation.png` (one panel per method with its 30-day MAE: the daily 24h forecasts over the evaluation window, joined into one line next to the observations, with a dotted line at each issue time where a new 24h forecast starts)
- `--plot-dir`: folder of the plots (default `data/plots/`, created if missing); the file names are fixed, so a new run overwrites them
- `--data-dir`: folder of the dataset (default `data/`)


### Evaluate all methods
To compare the methods over many present times, `evaluate` runs every method at 80 present times (the 1st of every 3rd month, 2007–2026) and saves every run in `data/evaluation.csv` (the pooled scores are in [METHODS_REPORT.md](METHODS_REPORT.md)):

```
python -m ts_weather_forecasting.evaluate                      # every 3 months, without the LSTM
python -m ts_weather_forecasting.evaluate --step-months 12     # faster
python -m ts_weather_forecasting.evaluate --methods-excluded   # with the LSTM (about 80 min longer)
```

## Temperatures Dataset

The cleaned dataset is a [Parquet](https://parquet.apache.org/) file (binary, typed, compressed) with a UTC hourly index and the columns `temperature_raw`, `temperature` and `interpolated`.

```python
import pandas as pd
df = pd.read_parquet('data/regensburg_hourly.parquet')
print(df.head())
print(df.dtypes)
```


## Data source

Hourly air temperature from the DWD Climate Data Center, station Regensburg (04104), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Details on files, format, gaps and time basis are in [DWD_STATION_04104.md](docs/DWD_STATION_04104.md).

Attribution: *Deutscher Wetterdienst (DWD), Climate Data Center (CDC), hourly station observations of air temperature, station Regensburg (04104).*
