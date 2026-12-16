# LSTM

How the `LSTM` method in `src/ts_weather_forecasting/methods/lstm.py` works.

## Idea

A **long short-term memory (LSTM) network** is a recurrent neural network: it reads a sequence one step at a time and updates an internal state, with gates that decide what to keep, forget and output. Here it reads the **last week** (168 hours) up to the issue time, and a dense layer maps its final state to the **24 next hours at once** (a direct multi-output forecast, no recursion).

$$
(x_{s-167}, \dots, x_s) \;\xrightarrow{\;\text{LSTM}\;}\; z_s \in \mathbb{R}^{32} \;\xrightarrow{\;\text{linear}\;}\; \left( \hat{a}(s+1), \dots, \hat{a}(s+24) \right)
$$

where $s$ is the issue time, $x_t$ the inputs of hour $t$, $z_s$ the state after the last hour and $\hat{a}$ the predicted scaled anomalies.

The network works on **anomalies from the climatology**, like the autoregressive model. The forecast for lead time $h$ is

$$
\hat{T}(s + h) = \sigma \, \hat{a}(s + h) + c(s + h)
$$

with $c$ the climatology ([CLIMATOLOGY.md](CLIMATOLOGY.md)) and $\sigma$ the standard deviation of the anomalies.

## Inputs and targets

Per input hour, 5 values:

- the scaled anomaly $(T - c) / \sigma$
- sin/cos of the hour of day
- sin/cos of the day of year

The targets are the scaled anomalies of the 24 hours after the issue time, from raw observations. The network has about 5,800 weights.

## Training at $t_0$

1. **Hold-out.** The last 60 days before $t_0$ are held out for early stopping. The climatology and $\sigma$ are fitted on the data up to $t_0 - 60$ days, so the held-out days stay unseen.
2. **Windows.** Training windows end at issue times in the 5 years before $t_0 - 60$ days, one every 2 hours (about 22,000 windows), with all 24 targets before $t_0 - 60$ days. Validation windows are issued in the held-out days. Issue times must be real observations, and windows touching a long gap are skipped.
3. **Optimization.** Adam on the mean squared error, in shuffled batches of 256 windows. After each epoch the error on the validation windows is measured; training stops after 3 epochs without improvement (at most 50), and the weights of the **best epoch** are kept. There is no refit on all data, which would double the training time.

The seed is fixed (0 by default, `forecast --seed` changes it), and PyTorch runs on one CPU thread (XGBoost and PyTorch each bring their own OpenMP library, which crash together with more threads).

## Prediction

The 168 hours up to $t_0$ form one input window (a long gap is filled with the last value before it); the network outputs the 24 scaled anomalies, which are rescaled and added to the climatology.

## Parameters

| Parameter | Value |
|---|---|
| Framework | PyTorch `nn.LSTM`, one layer |
| Hidden units | 32 |
| Input length | 168h |
| Inputs per hour | 5 (scaled anomaly, sin/cos hour, sin/cos day of year) |
| Output | dense layer, 24 values |
| Loss / optimizer | MSE / Adam, learning rate $\eta = 10^{-3}$ |
| Batch size | 256 |
| Training data | 5 years before $t_0 - 60$ days, a window every 2 hours |
| Validation period | last 60 days before $t_0$ |
| Epochs / patience | at most 50 / 3 |
| Seed / threads | 0 / 1 |

## Notes

- It learns its own representation of the last week instead of hand-built lags and rolling statistics.
- Working on anomalies plus climatology lets it extrapolate to unusual periods better than trees.
- It is the slowest method to train (about a minute per $t_0$ on one CPU thread).

## Sources

- Hochreiter, S. and Schmidhuber, J. (1997). *Long short-term memory.* Neural Computation 9(8), 1735–1780.
- Kingma, D. P. and Ba, J. (2015). *Adam: A method for stochastic optimization.* ICLR. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
- Prechelt, L. (1998). *Early stopping — but when?* In *Neural Networks: Tricks of the Trade*, Springer, 55–69.
- PyTorch documentation, `torch.nn.LSTM`: [pytorch.org/docs](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
