# Climatology baseline

How the `Climatology` baseline in `src/ts_weather_forecasting/methods/climatology.py` is built (the table itself is in `features.py`), and where the method comes from.

## Idea

A climatology forecast ignores the current weather. It predicts the **normal temperature** for the target time of year and time of day, estimated from past years:

$$
\hat{T}(t_0 + h) = c(t_0 + h) = c_{d,k}
$$

where $d$ is the day of year and $k$ the hour (UTC) of $t_0 + h$, and $c_{d,k}$ is the normal temperature at that day and hour.

## Construction

Like every method, the climatology is trained from scratch at each present time $t_0$. `fit(view)` builds a table with 366 rows (day of year) and 24 columns (hour, UTC) from the column `temperature_raw` of the view, i.e. from all observations from 2004 up to $t_0$. The number of years behind the table therefore grows with $t_0$: about 3 for a $t_0$ in 2007 (the earliest allowed), about 22 for a $t_0$ in 2026.

**Step 1: raw means.** Each cell is the mean of all observations up to $t_0$ at that day of year and hour. Missing hours are skipped.

$$
m_{d,k} = \frac{1}{N_{d,k}} \sum_{t \in \mathcal{T}_{d,k}} T(t)
$$

where $\mathcal{T}_{d,k}$ are the $N_{d,k}$ observed times up to $t_0$ with day of year $d$ and hour $k$. For example, $m_{32,12}$ is the mean of 1 February 12:00 UTC in 2004, 2005, … up to $t_0$ (3 to 22 values).

**Step 2: smoothing over the days of the year.** With so few values per cell, year-to-year weather noise makes the step-1 values jump from day to day. The true normal changes slowly through the year. Each cell is therefore replaced by the mean of the **same hour** over the 31 days centred on it (day $\pm 15$):

$$
c_{d,k} = \frac{1}{31} \sum_{j=-15}^{15} m_{d+j,k}
$$

- The smoothing runs **along the days only, separately for each hour**, so the daily cycle (warm afternoons, cold nights) is kept.
- The window **wraps around the year end** ($d + j$ is taken modulo 366), so 5 January also uses late-December values.
- Each smoothed cell rests on about $31 \times$ the number of years of observations: about 90 for a $t_0$ in 2007, about 680 for a $t_0$ in 2026.

**Prediction.** `predict(view)` looks up the table at the 24 target times $t_0 + 1\text{h}, \dots, t_0 + 24\text{h}$. The table is built once at $t_0$ and stays fixed while the method forecasts the 30 days after $t_0$, so no data after $t_0$ is used.

### Details and limitations

- **Short histories are noisy.** For an early $t_0$, each cell is an average over only a few years, so the table still carries some weather of those particular years. This is why $t_0$ starts in 2007: with at least 3 years of data, every day of the year is covered.
- **Day 366** only exists in leap years, so it has fewer values per hour than the other days. The smoothing evens this out.
- **Leap years shift the calendar by one day** (1 March is day 61 instead of day 60). With a 31-day window this is negligible.
- **Smoothing damps the seasonal peaks slightly.** A 31-day moving average reduces the amplitude of the annual cycle by about 1.2 %, i.e. about 0.1 °C at mid-summer and mid-winter for an amplitude of ±10 °C.
- **No trend.** The table is a plain average of all years up to $t_0$. If recent years are warmer than the earlier ones, the climatology is biased low. This is known as climate drift. WeatherBench 2 notes the same effect and does not correct for it either.
- Missing values are **skipped**, not filled with interpolated values: only real observations enter the mean.

## Results

Pooled over 80 present times (the 1st of every 3rd month at 12:00 UTC, 2007–2026), from `python -m ts_weather_forecasting.evaluate`:

| MAE °C | Forecast at $t_0$ | 30 days after $t_0$ |
|---|---|---|
| Persistence | 2.60 | 2.47 |
| Climatology | 3.23 | 3.20 |

The climatology error barely depends on the lead time, because the climatology does not use the latest observation. For a 24h horizon, persistence is better. Climatology becomes the better of the two at longer horizons, where today's weather says little about the target. In this project it is also used as an input feature of the other methods (ridge regression and XGBoost so far).

## Is the method widely used?

Yes. Climatology and persistence are the two standard **reference forecasts** in meteorology. Forecast skill is usually reported relative to them. The construction details vary:

| Source | Normals per | Smoothing |
|---|---|---|
| **This project** | day of year × hour | 31-day centred moving average, equal weights |
| **WeatherBench 2** (Rasp et al. 2024) | day of year × time of day, ERA5 1990–2019 | 61-day sliding window, weights decaying linearly to zero from the centre |
| **NOAA U.S. Climate Normals** (Arguez et al. 2012) | day of year (daily) and hour (hourly normals) | Harmonic (Fourier) fit of the annual cycle |
| **WMO standard normals** (WMO-No. 1203) | month (standard), 30-year periods | Guidance on 30-year averaging; daily products are left to national services |

WeatherBench 2, the benchmark used for current machine-learning weather models, builds its climatology baseline almost exactly like this project. It works per day of year and time of day, with a sliding window around each day, and gives the same reason: to remove sample noise, at the cost of a slightly reduced seasonal amplitude. Its window is wider (61 days) and triangular-weighted.

Possible refinements, not needed for M0: a triangular window like WeatherBench 2, or a harmonic fit like NOAA (a few sine/cosine terms per hour instead of a moving average).

## Sources

- Rasp, S. et al. (2024). *WeatherBench 2: A benchmark for the next generation of data-driven global weather models.* [arXiv:2308.15560](https://arxiv.org/abs/2308.15560). See the section on the climatology baseline.
- WeatherBench 2 documentation, `compute_climatology.py`: [weatherbench2.readthedocs.io](https://weatherbench2.readthedocs.io/en/latest/command-line-scripts.html)
- Arguez, A. et al. (2012). *NOAA's 1981–2010 U.S. Climate Normals: An Overview.* Bulletin of the American Meteorological Society 93(11), 1687–1697. [doi:10.1175/BAMS-D-11-00197.1](https://doi.org/10.1175/BAMS-D-11-00197.1)
- NOAA NCEI, *Daily temperature normals methodology* (harmonic fit): [PDF](https://www.ncei.noaa.gov/pub/data/normals/1981-2010/documentation/daily-temperature-normals-methodology.pdf)
- WMO (2017). *WMO Guidelines on the Calculation of Climate Normals*, WMO-No. 1203: [PDF](https://www.ncei.noaa.gov/pub/data/normals/WMO/Guidelines%20for%20the%20Calculation%20of%20Climate%20Normals.WMO%20No1203_en.pdf)
- Wilks, D. S. (2011). *Statistical Methods in the Atmospheric Sciences*, 3rd ed., Academic Press. Chapter 8, Forecast Verification: skill scores relative to climatology and persistence.
- Murphy, A. H. (1992). *Climatology, persistence, and their linear combination as standards of reference in skill scores.* Weather and Forecasting 7(4), 692–698.
