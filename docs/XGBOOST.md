# XGBoost

How the `XGBoost` method in `src/ts_weather_forecasting/methods/xgboost_model.py` works. Its features are shared with ridge regression and built in `features.py` (see [RIDGE.md](RIDGE.md#features)).

## Idea

**Gradient boosting** builds an **ensemble of regression trees** one after another; each new tree fits the residuals of the trees before it, scaled by the learning rate $\eta$:

$$
F_m(x) = F_{m-1}(x) + \eta \, f_m(x)
$$

Each tree $f_m$ minimizes the squared error plus an L2 penalty on its leaf values $w_{m,j}$, with strength $\lambda$:

$$
\frac{1}{2} \sum_{i} \left( y_i - F_{m-1}(x_i) - f_m(x_i) \right)^2 + \frac{\lambda}{2} \sum_{j} w_{m,j}^2
$$

Unlike ridge, a **single model** covers all 24 lead times. The training set is *stacked*: one row per (issue time $s$, lead $h$) pair, with the lead as an extra feature, so the trees can share what they learn across leads and split on the lead where it matters.

## Features

The 61 shared features (lags 0–47h and 168h, 6h and 24h rolling mean and standard deviation, sin/cos of the target hour and day of year, climatology at the target and anomaly at the issue time, temperature 24h and 168h before the target), plus the lead $h$.

## Training at $t_0$

Training runs in two steps, both on data up to $t_0$ only:

1. **Number of trees.** A first model is trained on the data up to $t_0 - 60$ days (with a climatology fitted on that data too) and evaluated after each tree on the forecasts issued in the last 60 days before $t_0$. Training stops when the validation MAE has not improved for 50 trees; the best number of trees is kept.
2. **Final model.** The climatology is refitted on all data up to $t_0$, and a model with that number of trees is trained on all data up to $t_0$, so the most recent weeks are not left out.

Training rows are issue times that are real observations, with raw targets; rows with a missing target, or whose features touch a long gap, are dropped. To bound the training time, a random **25%** of the issue times is kept per lead (about 1.1M rows at the latest $t_0$).

## Prediction

The features at $t_0$ for the 24 leads form 24 rows, one prediction each. Long gaps are left missing: XGBoost routes missing values natively down a learned default branch.

## Parameters

| Parameter | Value |
|---|---|
| API | native `xgb.train`, `tree_method = "hist"` |
| Objective / early-stopping metric | squared error / MAE |
| Learning rate | $\eta = 0.05$ |
| Maximum depth | 8 |
| Minimum child weight | 10 |
| Row / column subsample | 0.8 / 0.8 |
| L2 regularization | $\lambda = 1$ |
| Maximum number of trees | 2000 |
| Early-stopping rounds | 50 |
| Validation period | last 60 days before $t_0$ |
| Share of issue times per lead | 25% |
| Seed | 0 (default of `forecast --seed`) |

## Notes

- Trees are **piecewise constant**: they cannot predict beyond the range of targets seen for similar features, so they struggle in unusually warm or cold periods, and only approximate the near-linear dependence on the last observation at short leads.
- They capture non-linear interactions (daily cycle × season × lead) without hand-built features.

## Sources

- Chen, T. and Guestrin, C. (2016). *XGBoost: A scalable tree boosting system.* Proceedings of the 22nd ACM SIGKDD Conference, 785–794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
- Friedman, J. H. (2001). *Greedy function approximation: A gradient boosting machine.* Annals of Statistics 29(5), 1189–1232.
- XGBoost documentation: [xgboost.readthedocs.io](https://xgboost.readthedocs.io/)
