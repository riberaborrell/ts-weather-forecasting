# Autoregressive model

How the `Autoregressive` method in `src/ts_weather_forecasting/methods/autoregressive.py` works.

## Idea

The temperature is split into a **normal part**, the climatology `c(t)` for the day of year and hour ([CLIMATOLOGY.md](CLIMATOLOGY.md)), and an **anomaly** `a(t) = T(t) − c(t)`. The climatology carries the daily and seasonal cycles, so the anomaly is much closer to stationary and can be modelled by a linear autoregression with a few fixed lags:

```
a(t) = φ₀ + φ₁ a(t−1) + φ₂ a(t−2) + φ₃ a(t−3) + φ₂₄ a(t−24) + φ₄₈ a(t−48) + ε(t)
```

The short lags describe how an anomaly persists from hour to hour, the 24h and 48h lags how it repeats at the same hour of the previous days.

## Training at `t0`

1. The climatology table is fitted on all raw observations up to `t0`.
2. The coefficients `φ` are fitted by ordinary least squares (scikit-learn `LinearRegression`) on the **last 2 years** before `t0`. Inputs are anomalies of the gap-filled series, targets anomalies of the raw observations; rows whose lags or target touch a long gap are dropped.

## Prediction

The model predicts one hour ahead. The 24h forecast is built **recursively**: the prediction for `t0 + 1h` is fed back as the lag-1 input for `t0 + 2h`, and so on up to `t0 + 24h`. The 24h and 48h lags always refer to observed hours, since the lead is at most 24h. Finally the climatology is added back:

```
T̂(t0 + h) = â(t0 + h) + c(t0 + h)
```

A long gap in the 48h look-back is filled with the last value before it.

## Parameters

| Parameter | Value |
|---|---|
| Lags | 1, 2, 3, 24, 48h |
| Training window of the coefficients | last 2 years before `t0` |
| Climatology | all data up to `t0`, smoothed over 31 days |
| Estimator | ordinary least squares, with intercept |
| Multi-step strategy | recursive, 24 steps |

## Notes

- With 6 coefficients, the model is the simplest of the learned methods and trains in milliseconds.
- One model serves all leads, but its one-step errors **compound** along the recursion, so it loses accuracy with the lead compared with the direct methods (ridge, XGBoost, LSTM).
- The anomaly dynamics are assumed linear and the same all year round.

## Sources

- Box, G. E. P., Jenkins, G. M., Reinsel, G. C. and Ljung, G. M. (2015). *Time Series Analysis: Forecasting and Control*, 5th ed., Wiley. Chapter 3 (autoregressive processes).
- Hyndman, R. J. and Athanasopoulos, G. (2021). *Forecasting: Principles and Practice*, 3rd ed., OTexts. [otexts.com/fpp3](https://otexts.com/fpp3/). Chapter 9 (AR models), Chapter 3 (seasonal decomposition).
- Wilks, D. S. (2011). *Statistical Methods in the Atmospheric Sciences*, 3rd ed., Academic Press. Chapter 9 (time series, anomalies from the annual cycle).
