"""XGBoost: one gradient-boosted tree model for all leads, with the lead as a feature.

The training set is "stacked" (see `features.training_frame`): one row per
(issue time, lead time) pair, so the trees can share what they learn across leads.
"""

from typing import Any, Self

import numpy as np
import pandas as pd
import xgboost as xgb

from ts_weather_forecasting.core import HOUR, LEADS, DataView
from ts_weather_forecasting.features import (
    HISTORY_HOURS,
    climatology_table,
    stacked_features,
    training_frame,
)

# Hand-picked, not tuned: on the old fixed 2022 split, an optuna search gained only
# about 0.002 °C over these settings.
PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 10.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "eval_metric": "mae",
    "tree_method": "hist",
}
# Share of the issue times kept per lead: about 1.1M stacked rows at the latest t0,
# which bounds the training time; using all rows gained under 0.01 °C.
FRACTION = 0.25
VALIDATION_DAYS = 60
MAX_TREES = 2000
EARLY_STOPPING_ROUNDS = 50


def _train(
    train: tuple[pd.DataFrame, pd.Series],
    trees: int,
    seed: int,
    validation: tuple[pd.DataFrame, pd.Series] | None = None,
) -> xgb.Booster:
    return xgb.train(
        {**PARAMS, "seed": seed},
        xgb.DMatrix(*train),
        num_boost_round=trees,
        evals=[] if validation is None else [(xgb.DMatrix(*validation), "validation")],
        early_stopping_rounds=None if validation is None else EARLY_STOPPING_ROUNDS,
        verbose_eval=False,
    )


class XGBoost:
    """Gradient-boosted trees on the shared lag, rolling, calendar and climatology
    features.

    Training at `t0` runs in two steps. First, a model is fitted on the data up to
    `t0 - VALIDATION_DAYS` and early-stopped on the forecasts issued in the last
    `VALIDATION_DAYS` days before `t0`, which gives the number of trees. Then the
    model is refitted with that number of trees on all data up to `t0`, so that the
    most recent weeks are not left out.

    Args:
        seed: Seed for the sampling of the issue times and for XGBoost.
    """

    name = "xgboost"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.climatology: np.ndarray | None = None
        self.booster: xgb.Booster | None = None
        self.trees: int | None = None

    def fit(self, view: DataView) -> Self:
        self.trees = self._early_stopped_trees(view)
        self.climatology = climatology_table(view.history["temperature_raw"])
        frame = training_frame(
            view.history, self.climatology, fraction=FRACTION, seed=self.seed
        )
        self.booster = _train(frame, self.trees, self.seed)
        return self

    def _early_stopped_trees(self, view: DataView) -> int:
        """Number of trees with the lowest MAE on the last `VALIDATION_DAYS` days."""
        split = view.t0 - pd.Timedelta(days=VALIDATION_DAYS)
        # Targets after `split` are missing in the training slice, so no training
        # row overlaps the validation period; the climatology must not see it either.
        climatology = climatology_table(view.history["temperature_raw"].loc[:split])
        train = training_frame(
            view.history.loc[:split], climatology, fraction=FRACTION, seed=self.seed
        )
        validation = training_frame(view.history, climatology, start=split + HOUR)
        booster = _train(train, MAX_TREES, self.seed, validation)
        return booster.best_iteration + 1

    def predict(self, view: DataView) -> np.ndarray:
        # Trees route missing features natively, so a long gap needs no filling.
        temperature = view.history["temperature"].iloc[-HISTORY_HOURS:]
        features = stacked_features(
            temperature,
            pd.DatetimeIndex([view.t0] * len(LEADS)),
            np.array(LEADS),
            self.climatology,
        )
        return self.booster.predict(xgb.DMatrix(features)).astype(float)
