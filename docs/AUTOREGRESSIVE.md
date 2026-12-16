# Autoregressive model

How the `Autoregressive` method in `src/ts_weather_forecasting/methods/autoregressive.py` works.

## Idea

The temperature is split into a **normal part**, the climatology $c(t)$ for the day of year and hour ([CLIMATOLOGY.md](CLIMATOLOGY.md)), and an **anomaly** $a(t) = T(t) - c(t)$. The climatology carries the daily and seasonal cycles, so the anomaly is much closer to stationary and can be modelled by a **linear autoregression** with a few fixed lags:

$$
a(t) = \varphi_0 + \sum_{\ell \in \mathcal{L}} \varphi_\ell \, a(t - \ell) + \varepsilon(t), \qquad \mathcal{L} = \{1, 2, 3, 24, 48\}
$$

where $\varphi_0$ is the intercept, $\varphi_\ell$ the coefficient of the lag of $\ell$ hours and $\varepsilon(t)$ the noise.

The short lags describe how an anomaly persists from hour to hour, the 24h and 48h lags how it repeats at the same hour of the previous days.

## Training at $t_0$

1. The climatology table is fitted on all raw observations up to $t_0$.
2. The coefficients $\varphi$ are fitted by ordinary least squares (scikit-learn `LinearRegression`) on the **last 2 years** before $t_0$. Inputs are anomalies of the gap-filled series, targets anomalies of the raw observations; rows whose lags or target touch a long gap are dropped.

## Prediction

The model predicts one hour ahead. The 24h forecast is built **recursively**: the prediction for $t_0 + 1\text{h}$ is fed back as the lag-1 input for $t_0 + 2\text{h}$, and so on up to $t_0 + 24\text{h}$. The 24h and 48h lags always refer to observed hours, since the lead is at most 24h. Finally the climatology is added back:

$$
\hat{T}(t_0 + h) = \hat{a}(t_0 + h) + c(t_0 + h)
$$

A long gap in the 48h look-back is filled with the last value before it.

## Parameters

| Parameter | Value |
|---|---|
| Lags | $\ell = 1, 2, 3, 24, 48$ hours |
| Training window of the coefficients | last 2 years before $t_0$ |
| Climatology | all data up to $t_0$, smoothed over 31 days |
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
