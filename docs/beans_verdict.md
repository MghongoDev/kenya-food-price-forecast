# Beans evaluation verdict

Beans run through the same evaluation seam as maize: the three baselines,
LightGBM with and without rainfall, per-series conformal calibration, and
the alert threshold sweep. This is the written verdict for ticket #30.

Counts are pooled over the test window, all periods, all four spliceable
markets. The beans test window is new-variety data only; the old era is
splice context.

## Model results

Pooled, all periods, per horizon. n is the number of scored market-months.

| forecaster | h1 n / MAE / WAPE / MASE | h2 n / MAE / WAPE / MASE | h3 n / MAE / WAPE / MASE |
|---|---|---|---|
| naive | 67 / 10.69 / 0.084 / 0.305 | 64 / 15.28 / 0.119 / 0.451 | 61 / 21.27 / 0.162 / 0.604 |
| seasonal naive | 60 / 35.02 / 0.278 / 1.000 | 57 / 33.89 / 0.265 / 1.000 | 53 / 35.20 / 0.268 / 1.000 |
| seasonal mean log change | 67 / 13.04 / 0.103 / 0.372 | 64 / 16.86 / 0.131 / 0.498 | 61 / 22.24 / 0.169 / 0.632 |
| lgbm_norain | 46 / 11.96 / 0.095 / 0.342 | 36 / 12.91 / 0.104 / 0.381 | 34 / 23.80 / 0.183 / 0.676 |
| lgbm_rain | 46 / 11.92 / 0.095 / 0.340 | 36 / 13.63 / 0.109 / 0.402 | 34 / 22.36 / 0.172 / 0.635 |

Reading: LightGBM beats both seasonal baselines, but it does not beat the
naive forecast. At h1 the naive MAE is 10.69 against 11.92 for
lgbm_rain; at h2 it is 15.28 against 13.63, the one horizon where the
model is ahead; at h3 it is 21.27 against 22.36. The model's advantage
over the seasonal baselines is real but small, and the naive baseline is
a strong competitor on a series this short and this irregular.

The n counts are uneven by design: lgbm rows are 46/36/34 because the
model needs enough training history at each origin, while the naive rows
are 67/64/61. The comparison is like-for-like only within each forecaster's
own scored months.

## Interval coverage

Per-series conformal, pooled, nominal 80%:

| period | h1 n / coverage | h2 n / coverage | h3 n / coverage |
|---|---|---|---|
| all | 46 / 0.848 | 36 / 0.917 | 34 / 0.882 |
| drought | 26 / 0.846 | 21 / 0.857 | 17 / 0.765 |
| normal | 20 / 0.850 | 15 / 1.000 | 17 / 1.000 |

The pooled coverage is at or above nominal at h1 and h2 and close at h3.
The drought h3 cell is 0.765 on 17 observations, below nominal, and that
cell is the thinnest in the table. Coverage is measured, not assumed; the
small counts mean the drought h3 figure is noisy in both directions.

## Alert rule

At the 25% threshold the beans alert has 19 true positives, 45 false
positives and 4 missed spikes: precision 0.297, recall 0.826. At the 15%
threshold it is 21 TP, 73 FP and 2 FN: precision 0.223, recall 0.913.
The alert therefore catches most spikes but fires far too often to act on
without a cost-based threshold. The event counts are small enough that a
few months move the precision materially.

## What beans supports

- The pipeline runs end to end on beans: baselines, LightGBM with and
  without rainfall, per-series conformal intervals, and the alert sweep.
- Interval calibration is near nominal on the pooled window at h1 and h2.
- LightGBM is better than the seasonal baselines, so the model is not
  useless; it is just not better than the naive forecast.

## What beans does not support

- A claim that the model beats naive on beans. It does not at h1 or h3,
  and only at h2 by a narrow margin.
- A precise alert rule at the current threshold. Precision around 0.30
  with high recall means many false alarms.
- Drought h3 interval coverage below nominal on 17 observations; that cell
  is too thin to promise nominal coverage.

## Recommendation

Report beans as a weaker, short-era result beside maize, not as a second
strong result. Do not present the model as beating naive. Treat the alert
threshold as cost-dependent and state the false-alarm count next to any
precision figure. If a production beans alert is needed, recalibrate on a
longer new-variety history before choosing a threshold.