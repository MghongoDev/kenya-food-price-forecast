"""Phase 5 alert rule (issue #10).

The model alert: fire when the conformal interval upper bound at t+h
implies a rise above the alert threshold. The alert threshold is swept
to produce a precision-recall curve; the lead-time distribution
(months of warning) is measured on true positives.

Built on the Phase 4 conformal intervals and the Phase 3 lgbm_rain
forecasts. The spike definition (src/spikes.py) sets the target; the
alert threshold is a separate, stricter knob on the implied rise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import months_ahead
from src.spikes import THRESHOLD as SPIKE_THRESHOLD

ALERT_THRESHOLDS = np.round(np.arange(0.0, 0.51, 0.05), 2)  # implied-rise sweep
MOMENTUM_THRESHOLD = 0.10  # "price already rose more than 10% last month"


def classify_alerts(
    scored: pd.DataFrame,
    spikes: pd.DataFrame,
    alert_threshold: float,
) -> pd.DataFrame:
    """Merge scored forecasts (with intervals) with spike events on
    (series, market_id, origin, horizon); classify each row TP/FP/FN/TN at
    the given alert threshold. alert_fired = upper >= (1+threshold) *
    price_origin."""
    m = scored.merge(
        spikes[["series", "market_id", "origin", "horizon", "price_origin", "spike"]],
        on=["series", "market_id", "origin", "horizon"],
        how="inner",
    )
    m["alert_fired"] = m["upper"] >= (1 + alert_threshold) * m["price_origin"]
    m["outcome"] = np.select(
        [m["alert_fired"] & m["spike"], m["alert_fired"] & ~m["spike"],
         ~m["alert_fired"] & m["spike"]],
        ["TP", "FP", "FN"],
        default="TN",
    )
    return m


def pr_curve(outcomes: pd.DataFrame, thresholds: np.ndarray) -> pd.DataFrame:
    """Precision and recall per series at each alert threshold."""
    rows = []
    wanted = {float(t) for t in thresholds}
    for (series, t), sub in outcomes.groupby(["series", "alert_threshold"]):
        if float(t) not in wanted:
            continue
        tp = int((sub["outcome"] == "TP").sum())
        fp = int((sub["outcome"] == "FP").sum())
        fn = int((sub["outcome"] == "FN").sum())
        rows.append({
            "series": series,
            "alert_threshold": float(t),
            "n": int(len(sub)),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "recall": tp / (tp + fn) if tp + fn else np.nan,
        })
    return pd.DataFrame(rows)


def lead_time_distribution(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Horizon distribution among true positives, per series (months of
    warning)."""
    tp = outcomes[outcomes["outcome"] == "TP"]
    if tp.empty:
        return pd.DataFrame(columns=["series", "horizon", "n_tp", "share"])
    totals = tp.groupby("series").size()
    rows = []
    for (series, h), g in tp.groupby(["series", "horizon"]):
        rows.append({
            "series": series,
            "horizon": int(h),
            "n_tp": int(len(g)),
            "share": float(len(g) / totals[series]),
        })
    return pd.DataFrame(rows)


def naive_momentum_outcomes(
    outcomes: pd.DataFrame,
    panel: pd.DataFrame,
    momentum_threshold: float = MOMENTUM_THRESHOLD,
) -> pd.DataFrame:
    """Add naive momentum alert outcomes to classified model outcomes.
    Fire when price[t-1] >= (1+momentum_threshold) * price[t-2]
    (last month's rise). Evaluated on the same spike targets as the
    model alert."""
    obs = panel[panel["observed"]].set_index(["series", "market_id", "month"])["price"]
    out = outcomes.copy()
    last_month_prices = []
    prior_month_prices = []
    for _, row in out.iterrows():
        last_month = months_ahead(row["origin"], -1)
        prior_month = months_ahead(row["origin"], -2)
        last_month_prices.append(obs.get((row["series"], row["market_id"], last_month), None))
        prior_month_prices.append(obs.get((row["series"], row["market_id"], prior_month), None))
    out["price_last_month"] = last_month_prices
    out["price_prior_month"] = prior_month_prices
    # 1e-9 tolerance: 1.1 * 100 = 110.00000000000001 in floating point
    out["naive_fired"] = [
        lp is not None and pp is not None
        and lp >= (1 + momentum_threshold) * pp - 1e-9
        for lp, pp in zip(out["price_last_month"], out["price_prior_month"])
    ]
    out["naive_outcome"] = np.select(
        [out["naive_fired"] & out["spike"], out["naive_fired"] & ~out["spike"],
         ~out["naive_fired"] & out["spike"]],
        ["TP", "FP", "FN"],
        default="TN",
    )
    return out


COST_RATIOS = (1.0, 5.0, 10.0)  # false-alarm : missed-spike
COST_ASSUMPTION = (
    "costs are assumptions, not measurements; real values would need "
    "to come from a response agency (e.g. WFP Kenya or the National "
    "Drought Management Authority) holding the response-cost data"
)


def expected_costs(pr_curve: pd.DataFrame, ratios: tuple[float, ...] = COST_RATIOS) -> pd.DataFrame:
    """Expected cost per threshold per ratio: (fp * 1 + fn * ratio) / n.
    Costs are assumptions (see COST_ASSUMPTION). Issue #12."""
    rows = []
    for ratio in ratios:
        for _, r in pr_curve.iterrows():
            cost = (r["fp"] * 1 + r["fn"] * ratio) / r["n"]
            rows.append({
                "series": r["series"],
                "cost_ratio": ratio,
                "alert_threshold": r["alert_threshold"],
                "expected_cost": cost,
                "assumption": COST_ASSUMPTION,
            })
    return pd.DataFrame(rows)


def pick_threshold(costs: pd.DataFrame, ratio: float, series: str | None = None) -> float:
    """The alert threshold that minimises expected cost at the given ratio,
    within one series when it is named."""
    sub = costs[costs["cost_ratio"] == ratio]
    if series is not None:
        sub = sub[sub["series"] == series]
    if sub.empty:
        return float("nan")
    return float(sub.loc[sub["expected_cost"].idxmin(), "alert_threshold"])


def _pr_from_outcomes(outcomes: pd.DataFrame, outcome_col: str) -> tuple[int, int, int]:
    """Count TP/FP/FN from an outcome column."""
    tp = int((outcomes[outcome_col] == "TP").sum())
    fp = int((outcomes[outcome_col] == "FP").sum())
    fn = int((outcomes[outcome_col] == "FN").sum())
    return tp, fp, fn


def naive_momentum_pr(outcomes: pd.DataFrame) -> dict:
    """Precision and recall of the naive momentum rule."""
    tp, fp, fn = _pr_from_outcomes(outcomes, "naive_outcome")
    return {
        "rule": "naive_momentum",
        "n": int(len(outcomes)),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
    }


if __name__ == "__main__":
    import json

    from src.backtest import make_origins, rolling_backtest
    from src.conformal import apply_conformal, fit_conformal
    from src.features import add_rain_features
    from src.model import choose_hyperparams, make_fit_predict
    from src.spikes import spike_events

    processed = Path("data/processed")
    panel = pd.read_parquet(processed / "panel.parquet")

    rain_features = None
    rain_path = Path("data/interim/rainfall.parquet")
    if rain_path.exists():
        rain_features = add_rain_features(pd.read_parquet(rain_path))

    # reuse the Phase 4 pipeline: tune, calibrate, score the test window.
    # Per series, so beans cannot move the maize halfwidth or the alert rule.
    from src.conformal import CAL_START, CAL_END, TEST_START, TEST_END

    cal_parts = []
    test_parts = []
    for series, s_panel in panel.groupby("series", sort=False):
        hp = choose_hyperparams(s_panel, rain_features, use_rain=True)
        print(f"hyperparams [{series}]: {json.dumps(hp)}", flush=True)
        fp = make_fit_predict(rain_features, use_rain=True, params_by_horizon=hp)
        cal_parts.append(rolling_backtest(s_panel, fp, make_origins(panel, CAL_START, CAL_END)))
        test_parts.append(rolling_backtest(s_panel, fp, make_origins(panel, TEST_START, TEST_END)))
    cal = pd.concat(cal_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    halfwidths = fit_conformal(cal)
    covered = apply_conformal(test, halfwidths)
    print(f"scored rows: {len(covered)}", flush=True)

    spikes = spike_events(panel)
    print(f"spike events: {len(spikes)} rows, {int(spikes['spike'].sum())} spikes", flush=True)

    frames = []
    for t in ALERT_THRESHOLDS:
        frames.append(
            classify_alerts(covered, spikes, alert_threshold=round(float(t), 2)).assign(
                alert_threshold=round(float(t), 2)
            )
        )
    outcomes = pd.concat(frames, ignore_index=True)

    curve = pr_curve(outcomes, ALERT_THRESHOLDS)
    curve.to_csv(processed / "alert_pr_curve.csv", index=False)
    print("\n== precision-recall curve (spike threshold = "
          f"{SPIKE_THRESHOLD:.0%})")
    print(curve.to_string(index=False))

    # lead time per threshold: the sweep ties both products together
    lt_rows = []
    for t in ALERT_THRESHOLDS:
        sub = outcomes[outcomes["alert_threshold"] == round(float(t), 2)]
        for _, row in lead_time_distribution(sub).iterrows():
            lt_rows.append({"alert_threshold": round(float(t), 2), **row.to_dict()})
    lt = pd.DataFrame(lt_rows, columns=["alert_threshold", "series", "horizon", "n_tp", "share"])
    lt.to_csv(processed / "alert_lead_time.csv", index=False)
    at_spike = lt[lt["alert_threshold"] == round(SPIKE_THRESHOLD, 2)]
    print("\n== lead-time distribution at the spike threshold")
    print(at_spike.to_string(index=False))

    # naive momentum comparison: the honest headline
    spike_outcomes = outcomes[outcomes["alert_threshold"] == round(SPIKE_THRESHOLD, 2)].copy()
    naive = naive_momentum_outcomes(spike_outcomes, panel)
    naive_row = naive_momentum_pr(naive)
    model_at_spike = curve[curve["alert_threshold"] == round(SPIKE_THRESHOLD, 2)].iloc[0]
    comparison = pd.concat([
        curve.assign(rule="model"),
        pd.DataFrame([{**naive_row, "alert_threshold": SPIKE_THRESHOLD,
                       "n": int(naive_row["n"]), "precision": naive_row["precision"],
                       "recall": naive_row["recall"]}]),
    ], ignore_index=True)
    comparison.to_csv(processed / "alert_comparison.csv", index=False)
    print("\n== model vs naive momentum at the spike threshold")
    print(f"model:  precision {model_at_spike['precision']:.3f}  recall {model_at_spike['recall']:.3f}")
    print(f"naive:  precision {naive_row['precision']:.3f}  recall {naive_row['recall']:.3f}")
    model_wins = (model_at_spike["precision"] >= naive_row["precision"]
                  and model_at_spike["recall"] >= naive_row["recall"])
    if model_wins:
        print("verdict: the model beats simple momentum on both axes")
    else:
        print("verdict: the model does not dominate momentum - higher recall, lower precision")
        print("  the right operating point depends on the cost ratio (below)")

    # cost analysis: expected cost across ratios, pick threshold per ratio
    costs = expected_costs(curve)
    costs.to_csv(processed / "alert_costs.csv", index=False)
    print("\n== expected cost (costs are assumptions, not measurements)")
    for ratio in COST_RATIOS:
        t = pick_threshold(costs, ratio)
        sub = costs[(costs["cost_ratio"] == ratio) & (costs["alert_threshold"] == t)]
        print(f"  ratio 1:{ratio:.0f} -> threshold {t:.2f}  "
              f"expected cost {sub['expected_cost'].iloc[0]:.3f}")
