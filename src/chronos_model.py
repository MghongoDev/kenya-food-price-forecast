"""Phase 6 Chronos zero-shot comparison (issue #6, tickets #17 and #18,
ADR 0012).

Chronos is a pretrained time-series foundation model: zero-shot
forecasting with no training on the target series. Ticket #17 verifies
the install (package, model id, licence) and the pipeline load. Ticket
#18 adds the fit_predict wrapper the rolling-origin harness calls.

Chronos needs a regular monthly context with no gaps. Gappy history
policy (ADR 0012): at each origin, build the trailing context window
ending at the origin from observed rows only. Interior gaps take a
straight line on the log price between the observed months on each
side, and trailing gaps carry the last observed log price forward to
the origin. Leading unobserved months are dropped. Each prediction row
carries gap_filled, which is true when any month in its context was
filled. A market with fewer than MIN_OBSERVED_MONTHS observed months in
the window abstains and returns no rows. Filling touches context only;
the harness still scores observed targets only.

Model card: https://huggingface.co/amazon/chronos-bolt-tiny
Licence: Apache-2.0 (verified on the model card, 2026-10-16).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import month_value, months_ahead

MODEL_ID = "amazon/chronos-bolt-tiny"   # smallest checkpoint; fast to load
LICENCE = "Apache-2.0"

CONTEXT_MONTHS = 60       # trailing context window ending at the origin
MIN_OBSERVED_MONTHS = 12  # fewer observed months in the window: abstain

PREDICTION_COLUMNS = [
    "series", "market_id", "horizon", "target_month", "price_pred", "gap_filled",
]


def load_pipeline(loader=None):
    """Load the Chronos pipeline from the Hugging Face Hub. Network
    call: the checkpoint downloads on first use, then caches. The
    loader parameter exists so tests can inject a fake."""
    if loader is not None:
        return loader(MODEL_ID)
    from chronos import BaseChronosPipeline

    # device_map="cpu": the only safe default for verification; a GPU
    # run would pass device_map="cuda" or a specific accelerator
    return BaseChronosPipeline.from_pretrained(MODEL_ID, device_map="cpu")


def forecast(context: pd.DataFrame, prediction_length: int = 3, loader=None) -> pd.DataFrame:
    """Zero-shot forecast via the pandas API: returns a frame with
    quantile columns 0.1, 0.5 (median), 0.9. The context is a
    DataFrame with a timestamp column and a value column. An id
    column is added if absent (one series per market)."""
    pipe = load_pipeline(loader=loader)
    df = context.rename(columns={"value": "target"})
    if "item_id" not in df.columns:
        df = df.assign(item_id="0")
    out = pipe.predict_df(
        df,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    return out[["0.1", "0.5", "0.9"]].reset_index(drop=True)


def _month_grid(start: str, end: str) -> list[str]:
    """Every calendar month from start to end, inclusive."""
    a, b = month_value(start), month_value(end)
    if a > b:
        return []
    return [f"{v // 12:04d}-{v % 12 + 1:02d}" for v in range(a, b + 1)]


def _market_context(
    observed: pd.DataFrame,
    origin: str,
    context_months: int,
    min_observed_months: int,
) -> tuple[pd.DataFrame, bool] | None:
    """Build one (series, market) context ending at the origin, or None
    when the observed history is too short. observed holds rows at or
    before the origin with observed true and a price."""
    start = months_ahead(origin, -(context_months - 1))
    window = observed[(observed["month"] >= start) & (observed["month"] <= origin)]
    if len(window) < min_observed_months:
        return None

    grid = _month_grid(window["month"].min(), origin)
    by_month = dict(zip(window["month"], window["price"]))
    log_price = pd.Series(
        [np.log(by_month[m]) if m in by_month else np.nan for m in grid],
        index=grid,
        dtype=float,
    )
    # interior gaps: straight line on the log scale between observed months
    log_price = log_price.interpolate(method="linear", limit_area="inside")
    # trailing gap up to the origin: carry the last observed price forward
    log_price = log_price.ffill()
    # leading months are dropped by construction: grid starts at the first observed month

    context = pd.DataFrame(
        {
            "month": grid,
            "timestamp": pd.to_datetime([f"{m}-01" for m in grid]),
            "value": np.exp(log_price.to_numpy()),
        }
    )
    gap_filled = len(grid) > len(window)
    return context, bool(gap_filled)


def make_fit_predict(
    loader=None,
    context_months: int = CONTEXT_MONTHS,
    min_observed_months: int = MIN_OBSERVED_MONTHS,
):
    """Harness contract: returns fit_predict(train, origin, horizons).
    Loads the pinned checkpoint once, then builds a context per series
    and market from observed rows at or before the origin and forecasts
    the whole batch in one pipeline call. The result carries one median
    forecast per series, market and horizon, plus a gap_filled flag."""
    pipe = load_pipeline(loader=loader)

    def fit_predict(train: pd.DataFrame, origin: str, horizons: tuple[int, ...]) -> pd.DataFrame:
        horizons = tuple(int(h) for h in horizons)
        if not horizons:
            return pd.DataFrame(columns=PREDICTION_COLUMNS)

        usable = train[
            (train["month"] <= origin) & train["observed"] & train["price"].notna()
        ]
        frames = []
        meta = {}
        for (series, market_id), group in usable.groupby(["series", "market_id"], sort=False):
            built = _market_context(
                group, origin, context_months, min_observed_months
            )
            if built is None:
                continue
            context, gap_filled = built
            item_id = f"{series}|{market_id}"
            frames.append(context.assign(item_id=item_id))
            meta[item_id] = (series, market_id, gap_filled)

        if not frames:
            return pd.DataFrame(columns=PREDICTION_COLUMNS)

        batch = pd.concat(frames, ignore_index=True)
        out = pipe.predict_df(
            batch[["item_id", "timestamp", "value"]].rename(columns={"value": "target"}),
            prediction_length=max(horizons),
            quantile_levels=[0.5],
            freq="MS",
        )
        out = out.assign(
            target_month=pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m")
        )
        wanted = {months_ahead(origin, h): h for h in horizons}
        rows = []
        for _, row in out[out["target_month"].isin(wanted)].iterrows():
            series, market_id, gap_filled = meta[row["item_id"]]
            rows.append(
                {
                    "series": series,
                    "market_id": market_id,
                    "horizon": wanted[row["target_month"]],
                    "target_month": row["target_month"],
                    "price_pred": float(row["0.5"]),
                    "gap_filled": gap_filled,
                }
            )
        result = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
        return result.sort_values(
            ["series", "market_id", "horizon"], kind="mergesort"
        ).reset_index(drop=True)

    return fit_predict


if __name__ == "__main__":
    context = pd.DataFrame({
        "timestamp": pd.date_range("2022-01", periods=24, freq="MS"),
        "value": [100.0 + i for i in range(24)],
    })
    out = forecast(context, prediction_length=3)
    print(f"model: {MODEL_ID}  licence: {LICENCE}")
    print(out.to_string(index=False))
