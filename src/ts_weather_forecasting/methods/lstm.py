"""LSTM: a recurrent network that reads the last week and forecasts the next 24 hours.

Each training window is one issue time `s`: the inputs are the 168 hours up to `s`,
each described by its scaled anomaly from the climatology and sin/cos of its hour and
day of year; the targets are the scaled anomalies of the 24 hours after `s`. The
network outputs all 24 hours at once from its state after the last input hour.
"""

from typing import Self

import numpy as np
import pandas as pd

# isort: off
# XGBoost and PyTorch each bring their own OpenMP library (seen on macOS, where
# XGBoost uses Homebrew's). XGBoost crashes unless its library is loaded first, and
# PyTorch crashes with more than one thread; for a network this small one thread is
# also faster.
import xgboost  # noqa: F401
import torch

# isort: on
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from ts_weather_forecasting.core import HORIZON, HOUR, DataView, forecast_times
from ts_weather_forecasting.features import climatology_at, climatology_table

# parameters
INPUT_HOURS = 168
HIDDEN_SIZE = 32
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MAX_EPOCHS = 50
PATIENCE = 3
TRAINING_YEARS = 5
TRAINING_STEP_HOURS = 2
VALIDATION_DAYS = 60

torch.set_num_threads(1)


def _inputs(
    temperature: pd.Series, climatology: np.ndarray, scale: float
) -> np.ndarray:
    """Per hour: scaled anomaly and sin/cos of the hour and of the day of year."""
    times = temperature.index
    hour_angle = 2 * np.pi * times.hour.to_numpy() / 24
    season_angle = 2 * np.pi * times.day_of_year.to_numpy() / 365.25
    anomaly = (temperature.to_numpy() - climatology_at(climatology, times)) / scale
    return np.column_stack(
        [
            anomaly,
            np.sin(hour_angle),
            np.cos(hour_angle),
            np.sin(season_angle),
            np.cos(season_angle),
        ],
    ).astype(np.float32)


class _Network(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, HIDDEN_SIZE, batch_first=True)
        self.head = nn.Linear(HIDDEN_SIZE, HORIZON)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map windows of shape (batch, hours, features) to (batch, `HORIZON`)."""
        states, _ = self.lstm(inputs)
        return self.head(states[:, -1])


class LSTM:
    """LSTM encoder with a dense 24-output head, trained on scaled anomalies.

    Training at `t0` holds out the last `VALIDATION_DAYS` days: the climatology and
    the scale are fitted on the data up to `t0 - VALIDATION_DAYS`, the network is
    trained on the windows of the `TRAINING_YEARS` years before, and the weights of
    the epoch with the lowest error on the windows issued in the held-out days are
    kept. There is no refit on all data, which would double the training time.

    Args:
        seed: Seed for the initial weights and the order of the training windows.
    """

    name = "lstm"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.climatology: np.ndarray | None = None
        self.scale: float | None = None
        self.network: _Network | None = None
        self.epochs: int | None = None

    def fit(self, view: DataView) -> Self:
        split = view.t0 - pd.Timedelta(days=VALIDATION_DAYS)
        start = split - pd.DateOffset(years=TRAINING_YEARS)
        raw = view.history["temperature_raw"]
        self.climatology = climatology_table(raw.loc[:split])
        self.scale = float(
            (
                raw.loc[:split]
                - climatology_at(self.climatology, raw.loc[:split].index)
            ).std()
        )

        # Inputs from the gap-filled series (NaN in long gaps), targets from the raw
        # observations; both on one hourly grid, so windows are slices of it.
        recent = view.history.loc[start - (INPUT_HOURS - 1) * HOUR :]
        inputs = _inputs(recent["temperature"], self.climatology, self.scale)
        targets = (
            (
                recent["temperature_raw"].to_numpy()
                - climatology_at(self.climatology, recent.index)
            )
            / self.scale
        ).astype(np.float32)

        # A window ending at position i uses inputs i-167..i and targets i+1..i+24.
        ends = np.arange(INPUT_HOURS - 1, len(recent) - HORIZON)
        complete_inputs = sliding_window_view(
            np.isfinite(inputs).all(axis=1), INPUT_HOURS
        )
        complete_targets = sliding_window_view(np.isfinite(targets), HORIZON)
        valid = (
            complete_inputs.all(axis=1)[ends - INPUT_HOURS + 1]
            & complete_targets.all(axis=1)[ends + 1]
            # Only real observations as issue times, as for the other methods.
            & np.isfinite(recent["temperature_raw"].to_numpy()[ends])
        )
        target_end = recent.index[ends] + HORIZON * HOUR
        training = ends[valid & (target_end <= split)][::TRAINING_STEP_HOURS]
        validation = ends[valid & (recent.index[ends] > split)]

        inputs = torch.from_numpy(np.nan_to_num(inputs))
        targets = torch.from_numpy(np.nan_to_num(targets))
        self.network, self.epochs = _train(
            inputs, targets, training, validation, self.seed
        )
        return self

    def predict(self, view: DataView) -> np.ndarray:
        # A long gap in the look-back is filled with the last value before it, so
        # that the forecast stays defined.
        temperature = view.history["temperature"].iloc[-INPUT_HOURS:].ffill().bfill()
        window = torch.from_numpy(_inputs(temperature, self.climatology, self.scale))
        with torch.no_grad():
            anomaly = self.network(window[None])[0].numpy().astype(float)
        return anomaly * self.scale + climatology_at(
            self.climatology, forecast_times(view.t0)
        )


def _windows(
    inputs: torch.Tensor, targets: torch.Tensor, ends: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Input windows (batch, `INPUT_HOURS`, features) and targets (batch, `HORIZON`)."""
    ends = torch.from_numpy(ends)
    input_hours = ends[:, None] + torch.arange(-INPUT_HOURS + 1, 1)
    target_hours = ends[:, None] + torch.arange(1, HORIZON + 1)
    return inputs[input_hours], targets[target_hours]


def _train(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    training: np.ndarray,
    validation: np.ndarray,
    seed: int,
) -> tuple[_Network, int]:
    """Train with Adam on the MSE, early-stopped on the validation windows.

    Returns:
        The network with the weights of the best validation epoch, and that epoch.
    """
    torch.manual_seed(seed)
    network = _Network(inputs.shape[1])
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    loss_function = nn.MSELoss()
    validation_inputs, validation_targets = _windows(inputs, targets, validation)
    generator = torch.Generator().manual_seed(seed)

    best_loss, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, MAX_EPOCHS + 1):
        network.train()
        order = training[torch.randperm(len(training), generator=generator).numpy()]
        for batch in np.array_split(order, max(1, len(order) // BATCH_SIZE)):
            batch_inputs, batch_targets = _windows(inputs, targets, batch)
            optimizer.zero_grad()
            loss_function(network(batch_inputs), batch_targets).backward()
            optimizer.step()

        network.eval()
        with torch.no_grad():
            loss = loss_function(network(validation_inputs), validation_targets).item()
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = {k: v.clone() for k, v in network.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break

    network.load_state_dict(best_state)
    network.eval()
    return network, best_epoch
