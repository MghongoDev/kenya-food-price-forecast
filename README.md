# Kenya food price forecast

Forecasts wholesale white maize prices for five Kenyan markets one to three months ahead, with prediction intervals and a spike alert rule. Live app: <https://kenya-food-price-forecast-254.streamlit.app/>.

## Headline results

Pooled MAE in KES per kg, all periods (MASE vs. seasonal naive):

| Forecaster | h=1 | h=2 | h=3 |
|---|---|---|---|
| naive | 5.43 | 8.48 | 11.07 |
| seasonal_naive | 19.46 | 19.61 | 19.92 |
| seasonal_mean_log_change | 5.17 | 8.08 | 10.68 |
| lgbm_norain | 5.25 | 8.06 | 9.81 |
| lgbm_rain | 5.12 | 7.92 | 10.30 |
| chronos | 6.16 | 9.31 | 12.04 |

LGBM beats every baseline at every horizon. Rainfall helps at h=1 and h=2, hurts slightly at h=3.

Interval coverage (nominal 80%):

| Period | h=1 | h=2 | h=3 |
|---|---|---|---|
| all | 85% | 56% | 64% |
| drought 2022 | 77% | 37% | 38% |
| normal | 91% | 66% | 77% |

Coverage collapses in the drought year. The calm-2021 calibration does not transfer to the volatile 2022 regime.

Alert evaluation at the spike threshold (15%):

| Rule | Precision | Recall |
|---|---|---|
| model (conformal upper bound) | 0.30 | 0.75 |
| naive momentum | 0.36 | 0.26 |

The model does not dominate momentum. It trades precision for recall. The cost-optimal threshold depends on the false-alarm-to-miss ratio: 0.35 at 1:1, 0.00 at 1:5 and 1:10.

## Beans: a weaker, short-era result

Beans run through the same pipeline on four spliceable markets: Eldoret,
Kangemi, Kibuye and Wakulima. The new-variety era gives 16 to 31 observed
months per market. Pooled over all periods and all four markets:

| forecaster | h1 n / MAE | h2 n / MAE | h3 n / MAE |
|---|---|---|---|
| naive | 67 / 10.69 | 64 / 15.28 | 61 / 21.27 |
| lgbm_rain | 46 / 11.92 | 36 / 13.63 | 34 / 22.36 |
| chronos | 67 / 11.54 | 64 / 16.13 | 61 / 22.91 |

LightGBM beats the seasonal baselines but not the naive forecast. The naive
MAE is 10.69 against 11.92 at h1, 15.28 against 13.63 at h2, and 21.27
against 22.36 at h3. The model is a weaker, short-era result beside maize,
not a second strong result.

Pooled interval coverage is near nominal (0.85, 0.92, 0.88 at h1 to h3), but
the drought h3 cell is 0.765 on 17 observations. At the 25% alert threshold
the beans alert has 19 true positives, 45 false positives and 4 missed
spikes: precision 0.297, recall 0.826. At the 15% threshold it has 21 true
positives, 73 false positives and 2 missed spikes: precision 0.223, recall
0.913. The counts are small enough that a few months move the precision
materially.

## Chronos: a negative result

Chronos was not worth the complexity. On maize its MAE is 6.16, 9.31 and
12.04 against the naive forecast's 5.43, 8.48 and 11.07, on 135, 133 and
132 scored rows for both. On beans it is 11.54, 16.13 and 22.91 against
naive's 10.69, 15.28 and 21.27, on 67, 64 and 61 scored rows for both. It
also trails `lgbm_rain` at every maize horizon (6.16, 9.31 and 12.04 on
135, 133 and 132 rows against 5.12, 7.92 and 10.30 on 117, 109 and 103
rows) and on beans wins only at h1 (11.54 on 67 rows against 11.92 on 46
rows). It beats `seasonal_naive` on both series (maize 19.46, 19.61 and
19.92 on 135, 133 and 132 rows; beans 35.02, 33.89 and 35.20 on 60, 57
and 53 rows), but the naive forecast and LightGBM both set a higher bar.
Keep Chronos as a comparison row, not a production model.

## Quick start

```
git clone https://github.com/MghongoDev/kenya-food-price-forecast.git
cd kenya-food-price-forecast
make setup
make app
```

The app serves at http://localhost:8501. It reads only committed files from `data/processed/`; nothing trains at load time.

## Reproduce

```
make setup               # uv venv (CPython 3.12) + pinned requirements
make data                # panel from WFP Kenya CSVs
make rain                # CHIRPS rainfall via ClimateSERV API
make backtest-baselines  # naive, seasonal naive, seasonal mean change
make backtest-model      # LightGBM with and without rainfall
make backtest-chronos    # Chronos zero-shot comparison (downloads the tiny checkpoint)
make conformal           # split conformal intervals + coverage table
make alerts             # alert rule, PR curve, momentum comparison, costs
make dashboard-data      # precomputed files for the app
make app                 # serve the dashboard locally
make test
```

## Data sources

- **WFP Kenya food prices** (VAM Data Store, via HDX). Committed snapshot in `data/raw/`. Attribution required; the dataset may be redistributed with it.
- **CHIRPS rainfall** (UC Santa Barbara) via the ClimateSERV API. Daily rainfall averaged over a 25km-radius polygon around each market, summed to monthly totals. Public domain. Citation: Funk, C., Peterson, P., Landsfeld, M., et al. (2015). *Scientific Data* 2, 150066.

## Architecture

- Panel: one row per market and month, spliced across the 2020 series rename (ADR 0006, 0007).
- Features: lags 1, 2, 3, 6, 12; rolling mean and volatility; month of year; cross-market relative price; missing-lag indicator; rainfall observed up to the origin only.
- Model: direct per-horizon LightGBM, one model per horizon, trained on log price change (ADR 0005).
- Intervals: hand-rolled split conformal, calibrated per horizon on a 2021 validation block (ADR 0003).
- Alerts: fire when the conformal upper bound implies a rise above the spike threshold (ADR 0009).
- Deploy: Streamlit Community Cloud (ADR 0004).

Design decisions live in `docs/adr/`. Terminology in `GLOSSARY.md`. Phase checkpoints in GitHub issues (spec: #8).

## Limitations

- Conformal coverage assumes exchangeability, which time series violate. Coverage is measured, not assumed.
- The alert threshold was set from the base rate; costs are assumptions, not measurements.
- The model does not dominate naive momentum on both axes.
- Prices before 2020 are spliced from two series names.
- The latest actual price reaches about one month back (publication lag).
- Chronos is a point forecast from the small `amazon/chronos-bolt-tiny` checkpoint. Its context is the trailing 60 months ending at the origin. Missing months are filled from observed prices only: interior gaps on a straight log line, trailing gaps carry the last observed price forward to the origin, and leading gaps are dropped. Markets with under 12 observed months in the window abstain.

## What would change my mind

- New policies: import-duty changes, export bans, or subsidies that break the link between rainfall and price.
- Structural breaks: currency moves or market restructuring that makes the past a poor guide.
- Thin data: a market with long observed gaps where features and calibration cannot be estimated.
- Rainfall signal: a longer rain record showing the h=1-2 gain was noise.

## Licence

Data: [WFP Kenya prices](https://data.humdata.org/dataset/wfp-food-prices-for-kenya) per HDX terms; CHIRPS public domain.
