# Time Series Weather Forecasting (ts-weather-forecasting)

## Summary
Short-term **temperature forecasting** for Regensburg, Germany. Given hourly air-temperature records from the DWD station Regensburg (04104) and a configurable *present time* $t_0$, every method is trained from scratch on the data up to $t_0$. The tool prints 
1. the latest observation and the **24h-ahead forecast** of each method, 
2. the **accuracy** of that forecast, 
3. and the accuracy of the 24h forecasts it issues once a day over the 30 days after $t_0$ (to judge each method on more than one forecast) 

Training and forecasting only ever use data up to $t_0$, so any past $t_0$ can be replayed without look-ahead leakage.

## Methods

At a present time $t_0$ the methods are trained on the data up to $t_0$. Then each one issues a 24h forecast every day for the 30 days after $t_0$, without retraining, and is scored against the observations.

Example at $t_0$ = 2023-01-01 12:00 UTC, in °C:

| Method | MAE at $t_0$ | RMSE at $t_0$ | MAE 30 days after $t_0$ | RMSE 30 days after $t_0$ |
|---|---|---|---|---|
| Persistence | 1.38 | 1.51 | 1.92 | 2.56 |
| Climatology | 6.54 | 6.76 | 3.24 | 4.21 |
| Autoregressive | 0.92 | 1.14 | 1.51 | 2.15 |
| Ridge regression | 0.70 | 0.85 | 1.50 | 2.17 |
| XGBoost | **0.62** | **0.76** | **1.42** | **1.97** |
| LSTM | 0.67 | 0.86 | 1.44 | 2.04 |

<sub>The columns at $t_0$ score the 24 hours of the forecast issued at $t_0$; the columns 30 days after $t_0$ score the 30 daily 24h forecasts.</sub>

Both scores compare the forecast $\hat{y}_i$ with the observation $y_i$ over the $n$ scored hours:

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \left| \hat{y}_i - y_i \right| \qquad \text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left( \hat{y}_i - y_i \right)^2}
$$

- **Mean absolute error (MAE)**: the typical error, in °C.
- **Root mean squared error (RMSE)**: also in °C, but large errors weigh more, so $\text{RMSE} \geq \text{MAE}$, and a large gap between them means a few large misses.

All hyperparameters are fixed in the code; nothing is tuned per $t_0$.

#### Persistence Baseline
The forecast for lead time $h$ is the observation 24 hours before the target time:

$$
\hat{T}(t_0 + h) = T(t_0 + h - 24), \qquad h = 1, \dots, 24 \qquad \text{(hours)}.
$$

#### Climatology Baseline
The forecast for $t_0 + h$ is the mean of the training years for each day of year and hour, smoothed over 31 days (previous 15 days + next 15 days). For further details in how it is built, and where the method comes from, see [CLIMATOLOGY.md](docs/CLIMATOLOGY.md).

#### Autoregressive Model
A linear autoregressive (AR) model (scikit-learn `LinearRegression`) on the anomaly $a(t) = T(t) - c(t)$ of the temperature $T$ from the climatology $c$, iterated hour by hour to build the 24h forecast; the climatology is added back. Details in [AUTOREGRESSIVE.md](docs/AUTOREGRESSIVE.md).
- Lags: 1, 2, 3, 24 and 48h
- Training data: the last 2 years before $t_0$ for the AR coefficients, all data up to $t_0$ for the climatology

#### Ridge Regression
One linear model per lead time (24 models), each a scikit-learn pipeline of `StandardScaler` and `Ridge`, on features shared with XGBoost (`features.py`). Details in [RIDGE.md](docs/RIDGE.md).
- Regularization strength: $\alpha = 10$
- Features:
  - lags 0–47h and 168h;
  - 6h and 24h rolling mean and standard deviation;
  - sin/cos of the target hour and day of year;
  - climatology at the target time and anomaly at $t_0$;
  - observation 24h and 168h before the target time
- Training data: all issue times up to $t_0$ that are real observations, without rows touching a long gap

#### XGBoost
A single gradient-boosted tree model covers all 24 lead times, with the lead as a feature (one training row per issue time and lead), on the ridge features. The number of trees comes from early stopping on the last 60 days before $t_0$; the final model is then trained with that number of trees on all data up to $t_0$. Details in [XGBOOST.md](docs/XGBOOST.md).
- `xgb.train` native API, `tree_method = "hist"`, squared-error objective, MAE as early-stopping metric
- Learning rate $\eta = 0.05$, maximum depth 8, minimum child weight 10, subsample 0.8, column sample 0.8, L2 regularization $\lambda = 1$
- At most 2000 trees, early stopping after 50 rounds without improvement
- Training data: a random 25% of the issue times per lead (about 1.1M rows at the latest $t_0$), seed 0 by default

#### LSTM
A recurrent network (PyTorch `nn.LSTM`) reads the 168 hours up to the issue time and a dense layer maps its last state to the anomalies of the next 24 hours, all at once; the climatology is added back. Details in [LSTM.md](docs/LSTM.md).
- One layer of 32 hidden units; inputs per hour: the anomaly from the climatology divided by its standard deviation, and sin/cos of the hour and day of year
- Adam, learning rate $\eta = 10^{-3}$, batches of 256 windows, mean squared error, seed 0 by default, one CPU thread
- Training data: a window every 2 hours from the 5 years before $t_0 - 60$ days; climatology and scaling fitted on all data up to $t_0 - 60$ days
- Early stopping on the last 60 days before $t_0$: at most 50 epochs, patience 3, weights of the best epoch kept, no refit

## Quickstart

```
make develop                                  # creates venv/ and installs the package with test extras
source venv/bin/activate                      # or call venv/bin/python instead of python below
python -m ts_weather_forecasting.fetch_data   # downloads the DWD data once and builds data/regensburg_hourly.parquet
python -m ts_weather_forecasting.forecast --present-time "2025-03-14 12:00"
make tests
```

The three commands are modules of the package, `fetch_data`, `forecast` and `evaluate`, run with `python -m` and the Python of the virtual environment. They can be called from any folder: by default they always use the `data/` folder of the repository.

## Usage

Each command documents its options with `--help`.

### Fetch Data

The command 
```bash
python -m ts_weather_forecasting.fetch_data
```
1. downloads the hourly air temperature of Regensburg from DWD Open Data (the historical and the recent file) into `data/raw/`,
2. merges and cleans them,
3. and saves the dataset as `data/regensburg_hourly.parquet`. 

The download happens only once: a second run uses the cached dataset.

### Forecast at a present time

The command 
```bash
python -m ts_weather_forecasting.forecast --present-time "<t0>"
```
1. trains every method from scratch on the observations up to $t_0$,
2. prints the 24h forecast of each method next to the observations, and its accuracy,
3. repeats the 24h forecast once a day at the hour of $t_0$ over the next 30 days, each time from the observations up to that day, with the models trained at $t_0$ (no retraining), and prints the accuracy over these 30 forecasts.
   
Notice that every forecast is 24h ahead; nothing is forecast 30 days ahead. A present time $t_0$ is read as UTC. It must be on a full hour and have a real observation (not missing or interpolated), and lie between 2007-01-01 and 30 days before the last observation; otherwise the command stops with the reason.

The 30 daily forecasts of each method at $t_0$ = 2023-01-01 12:00 UTC, next to the observations:

<img src="img/24h-daily-forecasts.png" width="600" alt="Daily 24h forecasts of each method over the 30 days after 2023-01-01 12:00 UTC, next to the observed temperature">

### Evaluate all methods
To compare the methods over many present times, the command `evaluate` runs every method (except the LSTM) at 80 present times (the 1st of every 3rd month, 2007–2026) and saves every run in `data/evaluation.csv`:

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
