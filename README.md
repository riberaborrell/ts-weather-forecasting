# ts-weather-forecasting

## Summary
Short-term temperature forecasting for Regensburg, Germany. Given hourly air-temperature records from the DWD station Regensburg (04104) and a configurable *present time* `t0`, the tool prints the latest observation, a 24h-ahead forecast from several methods and how accurate each method has been over the preceding 30 days. Only data up to `t0` is ever used, so any past `t0` can be replayed without look-ahead leakage.

## Methods
#### Persistence Baseline

#### XGBoost

#### LSTM


## Quickstart

```
make develop        # creates venv/ and installs the package with test extras
venv/bin/fetch_data # downloads the DWD data once and builds data/regensburg_hourly.parquet
make tests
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
Details on files, format, gaps and time basis are in [DWD_STATION_04104.md](DWD_STATION_04104.md).

Attribution: *Deutscher Wetterdienst (DWD), Climate Data Center (CDC), hourly station observations of air temperature, station Regensburg (04104).*
