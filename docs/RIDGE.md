# Ridge regression

How the `RidgeRegression` method in `src/ts_weather_forecasting/methods/ridge.py` works. Its features are shared with XGBoost and built in `features.py`.

## Idea

A **direct multi-step** forecast: one linear model per lead time $h = 1, \dots, 24$ predicts the temperature at $t_0 + h$ from features known at $t_0$. Each model is a **ridge regression**, i.e. **least squares** with an **L2 penalty** on the coefficients:

$$
\hat{\beta}_h = \arg\min_{\beta} \sum_{s} \left( y_{s+h} - \beta_0 - x_{s,h}^\top \beta \right)^2 + \alpha \lVert \beta \rVert_2^2
$$

where $s$ runs over the training issue times, $x_{s,h}$ are the standardized features, $y_{s+h}$ is the observed temperature, $\beta_0$ the intercept (not penalized) and $\alpha$ the regularization strength. The penalty keeps the coefficients stable when many inputs are strongly correlated, as consecutive hourly lags are.

## Features

61 features per (issue time, lead), all computed from values at or before the issue time:

| Group | Features |
|---|---|
| Lags | temperature $T(s - k)$ for $k = 0, \dots, 47$ and $k = 168$ hours (49 values) |
| Rolling statistics | mean and standard deviation over the last 6h and 24h |
| Calendar of the target | sin/cos of the hour and of the day of year of $s + h$ |
| Climatology | climatology $c(s + h)$; anomaly $a(s) = T(s) - c(s)$ |
| Same hour | temperature $T(s + h - 24\text{h})$ and $T(s + h - 168\text{h})$ |

The last two are always observed, since the lead is at most 24h. The lead itself is constant within a per-lead model and is left out.

## Training at $t_0$

1. The climatology table ([CLIMATOLOGY.md](CLIMATOLOGY.md)) is fitted on all raw observations up to $t_0$.
2. For each lead $h$, the training rows are all issue times $s$ up to $t_0$ that are real observations (not interpolated, not missing). Inputs come from the gap-filled series, the target is the raw observation at $s + h$. Rows whose target lies after $t_0$, is missing, or whose features touch a long gap are dropped.
3. Each model is a scikit-learn pipeline `StandardScaler` → `Ridge` with strength $\alpha$; the scaling is fitted on the training rows only.

## Prediction

The features at $t_0$ are built from the last 170 hours. A long gap in this look-back is filled with the last value before it, so the forecast stays defined. Each of the 24 models predicts its own lead.

## Parameters

| Parameter | Value |
|---|---|
| Regularization strength | $\alpha = 10$ |
| Lags | 0–47h and 168h |
| Rolling windows | 6h, 24h |
| Climatology smoothing | 31 days |
| Training data | all issue times from 2004 up to $t_0$ |

## Notes

- A linear model **extrapolates**: an unusually warm or cold spell outside the range seen in training still gets a sensible forecast, unlike with trees.
- Non-linear effects (e.g. how the daily cycle depends on the season) only enter through the features.
- 24 separate models need no recursion, so errors do not compound with the lead.

## Sources

- Hoerl, A. E. and Kennard, R. W. (1970). *Ridge regression: Biased estimation for nonorthogonal problems.* Technometrics 12(1), 55–67.
- Ben Taieb, S., Bontempi, G., Atiya, A. F. and Sorjamaa, A. (2012). *A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition.* Expert Systems with Applications 39(8), 7067–7083 (direct vs. recursive strategies).
- Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed., Springer. Section 3.4.1.
