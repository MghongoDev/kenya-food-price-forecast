"""Phase 6 Chronos backtest and results row (issue #6, ticket #19,
ADR 0012).

Runs the Chronos forecaster from src/chronos_model through the
rolling-origin backtest on the full test window, 2022-01 to 2026-05 at
horizons 1 to 3, for both maize and beans. Writes the scored rows, a
metrics table in the existing metric_table shape with the count n on
every row and MASE against seasonal naive, and appends the chronos rows
to the results table model_metrics.csv.

The results table keeps the existing forecaster rows in their original
byte form: the existing CSV is read with round_trip float parsing and
only the stale chronos rows are replaced on a rerun.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.backtest import make_origins, rolling_backtest
from src.baselines import seasonal_naive
from src.chronos_model import make_fit_predict
from src.metrics import metric_table

FORECASTER = "chronos"
TEST_START, TEST_END = "2022-01", "2026-05"
HORIZONS = (1, 2, 3)


def backtest_chronos(
    panel: pd.DataFrame,
    origins: list[str],
    loader=None,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Scored Chronos rows through the rolling-origin harness on observed
    targets only, tagged with the forecaster name."""
    fp = make_fit_predict(loader=loader)
    scored = rolling_backtest(panel, fp, origins, horizons=horizons)
    return scored.assign(forecaster=FORECASTER)


def chronos_metric_table(
    scores: pd.DataFrame,
    reference_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Metrics table in the existing shape: n, MAE and WAPE in KES,
    MASE against the seasonal naive reference on the same groups."""
    return metric_table(scores, reference_scores).assign(forecaster=FORECASTER)


def merge_chronos_metrics(
    metrics: pd.DataFrame,
    results_path: Path,
) -> pd.DataFrame:
    """Add the chronos rows to the results table, replacing any chronos
    rows from an earlier run and keeping every other forecaster row."""
    if results_path.exists():
        existing = pd.read_csv(results_path, float_precision="round_trip")
        existing = existing[existing["forecaster"] != FORECASTER]
        combined = pd.concat([existing, metrics], ignore_index=True)
    else:
        combined = metrics.copy()
    combined.to_csv(results_path, index=False)
    return combined


def write_chronos_artifacts(
    panel: pd.DataFrame,
    processed: Path,
    loader=None,
    origins: list[str] | None = None,
    horizons: tuple[int, ...] = HORIZONS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the Chronos backtest over the test window (or the supplied
    origins), write scores and metrics, and add the chronos rows to
    model_metrics.csv."""
    processed = Path(processed)
    if origins is None:
        origins = make_origins(panel, TEST_START, TEST_END)

    scores = backtest_chronos(panel, origins, loader=loader, horizons=horizons)
    reference = rolling_backtest(
        panel, seasonal_naive, origins, horizons=horizons
    )
    metrics = chronos_metric_table(scores, reference)

    scores.to_csv(processed / "backtest_chronos_scores.csv", index=False)
    metrics.to_csv(processed / "chronos_metrics.csv", index=False)
    combined = merge_chronos_metrics(metrics, processed / "model_metrics.csv")
    return scores, metrics, combined


if __name__ == "__main__":
    processed = Path("data/processed")
    panel = pd.read_parquet(processed / "panel.parquet")
    origins = make_origins(panel, TEST_START, TEST_END)
    print(
        f"chronos: {len(origins)} origins {origins[0]}..{origins[-1]}",
        flush=True,
    )
    scores, metrics, combined = write_chronos_artifacts(
        panel, processed, origins=origins
    )
    print(f"chronos: {len(scores)} scored rows", flush=True)
    print(f"chronos: {len(metrics)} metric rows", flush=True)
    pooled = metrics[(metrics["market"] == "ALL") & (metrics["period"] == "all")]
    print(pooled[["series", "horizon", "n", "mae_kes", "wape", "mase"]]
          .to_string(index=False))
    print(
        f"results table: {processed / 'model_metrics.csv'} now carries "
        f"{metrics['forecaster'].nunique()} chronos forecaster with "
        f"{combined['forecaster'].nunique()} forecasters in total"
    )
