"""Forecasting methods, one module each, and the registry of the methods in use."""

from ts_weather_forecasting.core import Method
from ts_weather_forecasting.methods.autoregressive import Autoregressive
from ts_weather_forecasting.methods.climatology import Climatology
from ts_weather_forecasting.methods.lstm import LSTM
from ts_weather_forecasting.methods.persistence import Persistence
from ts_weather_forecasting.methods.ridge import RidgeRegression
from ts_weather_forecasting.methods.xgboost_model import XGBoost

# Name → class, in the order of the output columns.
METHODS: dict[str, type[Method]] = {
    method.name: method
    for method in [
        Persistence,
        Climatology,
        RidgeRegression,
        Autoregressive,
        XGBoost,
        LSTM,
    ]
}

# Methods with random training; their constructors take a `seed`. The others are
# deterministic.
SEEDED_METHODS = {XGBoost.name, LSTM.name}
