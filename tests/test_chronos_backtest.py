"""Phase 6 Chronos backtest tests (issue #6, ticket #19).

The seam is the results writer: scored rows, the metrics table in the
existing shape, and the chronos rows merged into model_metrics.csv.
The pipeline stays mocked so the suite runs offline.
"""
import numpy as np
import pandas as pd

from src.backtest import SCORE_COLUMNS
from src.chronos_backtest import (
    backtest_chronos,
    chronos_metric_table,
    write_chronos_artifacts,
)
from src.metrics import METRIC_ROWS


def _month_grid(start: str, end: str) -> list[str]:
    from src.backtest import month_value

    a, b = month_value(start), month_value(end)
    return [f"{v // 12:04d}-{v % 12 + 1:02d}" for v in range(a, b + 1)]


def _panel(series_prices, months, market_id=1, market="A"):
    rows = []
    for series, prices in series_prices.items():
        for month, price in zip(months, prices):
            rows.append(
                {
                    "series": series,
                    "market_id": market_id,
                    "market": market,
                    "month": month,
                    "price": price,
                    "observed": True,
                }
            )
    return pd.DataFrame(rows)


class _BatchPipeline:
    """Stand-in for the Chronos pipe: median = last context value + step."""

    def __init__(self, model_id):
        self.model_id = model_id
        self.calls = 0

    def predict_df(self, df, prediction_length, quantile_levels=None, **kwargs):
        self.calls += 1
        out = []
        for item_id, g in df.groupby("item_id", sort=False):
            g = g.sort_values("timestamp")
            last_ts = pd.to_datetime(g["timestamp"]).iloc[-1]
            last_value = float(g["target"].iloc[-1])
            for h in range(1, prediction_length + 1):
                out.append(
                    {
                        "item_id": item_id,
                        "timestamp": last_ts + pd.DateOffset(months=h),
                        "0.5": last_value + h,
                    }
                )
        return pd.DataFrame(out)


def _loader(model_id):
    return _BatchPipeline(model_id)


def _synthetic_panel(start="2020-01", end="2022-09"):
    months = _month_grid(start, end)
    panel = _panel(
        {
            "white_maize_wholesale": [100.0 + i for i in range(len(months))],
            "beans_wholesale": [10.0 + 0.5 * i for i in range(len(months))],
        },
        months,
    )
    return panel


def test_backtest_chronos_scores_both_series_across_horizons():
    panel = _synthetic_panel()
    scores = backtest_chronos(panel, ["2022-06"], loader=_loader)

    assert list(scores.columns) == [*SCORE_COLUMNS, "forecaster"]
    assert len(scores) == 6  # 2 series x 3 horizons
    assert set(scores["series"]) == {"white_maize_wholesale", "beans_wholesale"}
    assert set(scores["horizon"]) == {1, 2, 3}
    assert set(scores["forecaster"]) == {"chronos"}
    # fake pipeline: last value at 2022-06 plus horizon
    maize_h1 = scores[
        (scores["series"] == "white_maize_wholesale") & (scores["horizon"] == 1)
    ].iloc[0]
    assert maize_h1["target_month"] == "2022-07"
    assert np.isclose(maize_h1["price_pred"], 129.0 + 1)


def test_chronos_metric_table_reports_counts_and_mase_against_reference():
    base = {
        "series": "s",
        "market_id": 1,
        "market": "A",
        "origin": "2022-01",
        "horizon": 1,
    }
    scores = pd.DataFrame(
        [
            {**base, "target_month": "2022-02", "price_true": 10.0, "price_pred": 12.0},
            {**base, "target_month": "2023-02", "price_true": 20.0, "price_pred": 20.0},
        ]
    )
    reference = scores.assign(price_pred=[11.0, 11.0])  # errors: 1 in 2022, 9 in 2023
    table = chronos_metric_table(scores, reference)

    assert list(table.columns) == [*METRIC_ROWS, "forecaster"]
    assert set(table["forecaster"]) == {"chronos"}
    assert table["n"].notna().all() and (table["n"] > 0).all()

    pooled = table[(table["market"] == "ALL")].set_index("period")
    # pooled MAE: (2 + 0) / 2 = 1; reference MAE: (1 + 9) / 2 = 5 -> MASE 0.2
    assert pooled.loc["all", "n"] == 2
    assert np.isclose(pooled.loc["all", "mase"], 0.2)
    # drought: MAE 2 / ref 1 = 2.0 on one row; normal: 0 / 9 = 0.0
    assert pooled.loc["drought", "n"] == 1
    assert np.isclose(pooled.loc["drought", "mase"], 2.0)
    assert pooled.loc["normal", "n"] == 1
    assert np.isclose(pooled.loc["normal", "mase"], 0.0)


def test_write_chronos_artifacts_writes_scores_metrics_and_results(tmp_path):
    panel = _synthetic_panel()
    existing_line = (
        "all,1.0,A,beans_wholesale,1,10,1.2345678901234567,0.5,0.25,naive\n"
    )
    header = "period,market_id,market,series,horizon,n,mae_kes,wape,mase,forecaster\n"
    stale = (
        "all,1.0,A,beans_wholesale,1,10,9.0,0.9,0.9,chronos\n"
    )
    (tmp_path / "model_metrics.csv").write_text(header + existing_line + stale)

    scores, metrics, combined = write_chronos_artifacts(
        panel, tmp_path, loader=_loader, origins=["2022-06"], horizons=(1, 2, 3)
    )

    scores_df = pd.read_csv(tmp_path / "backtest_chronos_scores.csv")
    assert list(scores_df.columns) == [*SCORE_COLUMNS, "forecaster"]
    assert len(scores_df) == len(scores) == 6
    assert set(scores_df["forecaster"]) == {"chronos"}

    metrics_df = pd.read_csv(tmp_path / "chronos_metrics.csv")
    assert list(metrics_df.columns) == [*METRIC_ROWS, "forecaster"]
    assert len(metrics_df) == len(metrics)
    assert metrics_df["n"].notna().all() and (metrics_df["n"] > 0).all()
    assert set(metrics_df["forecaster"]) == {"chronos"}

    results_text = (tmp_path / "model_metrics.csv").read_text()
    assert existing_line in results_text  # untouched forecaster row keeps its bytes
    results = pd.read_csv(tmp_path / "model_metrics.csv", float_precision="round_trip")
    assert set(results["forecaster"]) == {"naive", "chronos"}
    # stale chronos row replaced, not duplicated
    assert (results["forecaster"] == "chronos").sum() == len(metrics_df)
    pooled = results[
        (results["forecaster"] == "chronos")
        & (results["market"] == "ALL")
        & (results["period"] == "all")
    ]
    for series in ("white_maize_wholesale", "beans_wholesale"):
        for horizon in (1, 2, 3):
            row = pooled[
                (pooled["series"] == series) & (pooled["horizon"] == horizon)
            ]
            assert len(row) == 1
            expected_n = len(
                scores[
                    (scores["series"] == series) & (scores["horizon"] == horizon)
                ]
            )
            assert row.iloc[0]["n"] == expected_n

    # a second run replaces chronos rows and still does not duplicate
    write_chronos_artifacts(
        panel, tmp_path, loader=_loader, origins=["2022-06"], horizons=(1, 2, 3)
    )
    again = pd.read_csv(tmp_path / "model_metrics.csv", float_precision="round_trip")
    assert (again["forecaster"] == "chronos").sum() == len(metrics_df)
    assert (again["forecaster"] == "naive").sum() == 1


def test_write_chronos_artifacts_defaults_to_the_full_test_window(tmp_path):
    panel = _synthetic_panel(start="2020-01", end="2026-08")
    scores, _, _ = write_chronos_artifacts(panel, tmp_path, loader=_loader)
    assert scores["origin"].min() == "2022-01"
    assert scores["origin"].max() == "2026-05"
    assert scores["origin"].nunique() == 53
    assert set(scores["series"]) == {"white_maize_wholesale", "beans_wholesale"}
