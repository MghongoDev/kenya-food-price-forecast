"""Phase 6 Chronos install tests (issue #17, ticket #17).

The seam is the model load: from_pretrained with a verified model id.
Tests mock from_pretrained so the suite stays offline; the real load
is exercised once in __main__ against the Hugging Face Hub.
"""
import numpy as np
import pandas as pd
import pytest

from src.backtest import rolling_backtest
from src.chronos_model import MODEL_ID, LICENCE, load_pipeline, forecast, make_fit_predict


class _FakePipeline:
    """Stands in for BaseChronosPipeline: records the model id, returns
    a fixed forecast."""

    def __init__(self, model_id):
        self.model_id = model_id

    def predict_df(self, df, prediction_length, quantile_levels=None, **kwargs):
        return pd.DataFrame({
            "timestamp": pd.date_range("2022-03", periods=prediction_length, freq="MS"),
            "item_id": ["0"] * prediction_length,
            "0.1": [100.0] * prediction_length,
            "0.5": [110.0] * prediction_length,
            "0.9": [120.0] * prediction_length,
        })


def test_model_id_is_a_chronos_checkpoint():
    assert MODEL_ID.startswith("amazon/chronos-")


def test_licence_is_apache_2():
    assert LICENCE == "Apache-2.0"


def test_load_pipeline_calls_from_pretrained_with_the_model_id():
    calls = {}

    def fake_loader(model_id):
        calls["model_id"] = model_id
        return _FakePipeline(model_id)

    pipe = load_pipeline(loader=fake_loader)
    assert calls["model_id"] == MODEL_ID
    assert pipe.model_id == MODEL_ID


def test_forecast_returns_a_frame_with_median_and_quantiles():
    context = pd.DataFrame({"timestamp": pd.date_range("2022-01", periods=24, freq="MS"),
                            "value": range(24)})
    out = forecast(context, prediction_length=3,
                   loader=lambda model_id: _FakePipeline(model_id))
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["0.1", "0.5", "0.9"]
    assert len(out) == 3
    assert (out["0.5"] == 110.0).all()


# --- ticket #18: fit_predict wrapper at the harness seam ----------------------


def _month_grid(start: str, end: str) -> list[str]:
    from src.backtest import month_value

    a, b = month_value(start), month_value(end)
    return [f"{v // 12:04d}-{v % 12 + 1:02d}" for v in range(a, b + 1)]


def _panel(series_prices, months, market_id=1, market="A"):
    """Panel rows with every month observed at the given price per series."""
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
                    "observed": price is not None,
                }
            )
    return pd.DataFrame(rows)


class _BatchPipeline:
    """Stand-in for the Chronos pipe: records each batch call and returns
    last context value + step as the median forecast."""

    def __init__(self, model_id):
        self.model_id = model_id
        self.calls = []

    def predict_df(self, df, prediction_length, quantile_levels=None, **kwargs):
        self.calls.append(
            {
                "df": df.copy(),
                "prediction_length": prediction_length,
                "quantile_levels": list(quantile_levels or []),
            }
        )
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


def test_fit_predict_returns_median_forecasts_for_each_series_and_horizon():
    months = _month_grid("2021-01", "2022-06")
    panel = _panel(
        {
            "white_maize_wholesale": [100.0] * len(months),
            "beans_wholesale": [10.0] * len(months),
        },
        months,
    )
    pipes = []

    def loader(model_id):
        pipe = _BatchPipeline(model_id)
        pipes.append(pipe)
        return pipe

    fp = make_fit_predict(loader=loader)
    preds = fp(panel, "2022-06", horizons=(1, 2, 3))

    assert list(preds.columns) == [
        "series", "market_id", "horizon", "target_month", "price_pred", "gap_filled"
    ]
    assert len(preds) == 6
    assert set(preds["series"]) == {"white_maize_wholesale", "beans_wholesale"}
    for series, base in (("white_maize_wholesale", 100.0), ("beans_wholesale", 10.0)):
        for h, target in ((1, "2022-07"), (2, "2022-08"), (3, "2022-09")):
            row = preds[(preds["series"] == series) & (preds["horizon"] == h)].iloc[0]
            assert row["target_month"] == target
            assert np.isclose(row["price_pred"], base + h)
            assert row["gap_filled"] == False  # noqa: E712

    # one pipeline load and one batched predict call for both series
    assert len(pipes) == 1
    assert len(pipes[0].calls) == 1
    call = pipes[0].calls[0]
    assert call["prediction_length"] == 3
    assert call["df"]["item_id"].nunique() == 2


def test_context_fills_interior_gaps_on_the_log_scale_and_flags_trailing_gap():
    months = _month_grid("2021-01", "2022-06")
    prices = [100.0] * len(months)
    # interior gap: June 2021 at 100 and August 2021 at 121, so July 2021
    # on a straight log line is sqrt(100 * 121) = 110
    june = months.index("2021-06")
    prices[june] = 100.0
    prices[months.index("2021-07")] = None
    prices[months.index("2021-08")] = 121.0
    # trailing gap: origin month unobserved; last observed price carries forward
    prices[-1] = None
    prices[-2] = 121.0
    panel = _panel({"white_maize_wholesale": prices}, months)
    pipes = []

    def loader(model_id):
        pipe = _BatchPipeline(model_id)
        pipes.append(pipe)
        return pipe

    fp = make_fit_predict(loader=loader)
    preds = fp(panel, "2022-06", horizons=(1,))

    assert len(preds) == 1
    assert preds.iloc[0]["gap_filled"] == True  # noqa: E712
    context = pipes[0].calls[0]["df"]
    by_month = dict(zip(context["timestamp"].dt.strftime("%Y-%m"), context["target"]))
    assert set(by_month) == set(months)
    assert np.isclose(by_month["2021-07"], 110.0)
    assert np.isclose(by_month["2021-08"], 121.0)
    assert np.isclose(by_month["2022-06"], 121.0)  # trailing carry-forward to origin
    assert context["target"].notna().all()


def test_context_window_caps_the_history_at_context_months():
    months = _month_grid("2019-01", "2022-06")
    panel = _panel({"white_maize_wholesale": [100.0] * len(months)}, months)
    pipes = []

    def loader(model_id):
        pipe = _BatchPipeline(model_id)
        pipes.append(pipe)
        return pipe

    fp = make_fit_predict(loader=loader, context_months=24)
    fp(panel, "2022-06", horizons=(1,))
    context = pipes[0].calls[0]["df"]
    assert len(context) == 24
    assert context["timestamp"].min().strftime("%Y-%m") == "2020-07"
    assert context["timestamp"].max().strftime("%Y-%m") == "2022-06"


def test_market_with_too_short_observed_history_abstains():
    months = _month_grid("2021-01", "2022-06")
    rows = []
    # market 1: 11 observed months in the window (below the 12-month minimum)
    for i, m in enumerate(months):
        rows.append({"series": "maize", "market_id": 1, "market": "A",
                     "month": m, "price": 100.0 if i < 11 else None,
                     "observed": i < 11})
    # market 2: every month observed
    for m in months:
        rows.append({"series": "maize", "market_id": 2, "market": "B",
                     "month": m, "price": 50.0, "observed": True})
    panel = pd.DataFrame(rows)
    fp = make_fit_predict(loader=lambda model_id: _BatchPipeline(model_id))
    preds = fp(panel, "2022-06", horizons=(1,))

    assert len(preds) == 1
    assert list(preds["market_id"]) == [2]


def test_fit_predict_ignores_rows_after_the_origin_and_unobserved_prices():
    months = _month_grid("2021-01", "2022-09")
    prices = [100.0] * len(months)
    panel = _panel({"maize": prices}, months)
    origin = "2022-06"
    clean = panel[panel["month"] <= origin].copy()
    # corrupt everything after the origin
    future = panel.copy()
    future.loc[future["month"] > origin, "price"] = 9999.0
    future.loc[future["month"] > origin, "observed"] = True

    pipes = []

    def loader(model_id):
        pipe = _BatchPipeline(model_id)
        pipes.append(pipe)
        return pipe

    fp = make_fit_predict(loader=loader)
    a = fp(clean, origin, horizons=(1, 2, 3))
    b = fp(future, origin, horizons=(1, 2, 3))
    pd.testing.assert_frame_equal(a, b)
    context = pipes[-1].calls[0]["df"]
    assert context["timestamp"].dt.strftime("%Y-%m").max() <= origin
    assert (context["target"] < 1000).all()

    # an unobserved row is a gap: its price is ignored and the month is filled
    unobserved = clean.copy()
    unobserved.loc[unobserved["month"] == "2022-03", "price"] = 7777.0
    unobserved.loc[unobserved["month"] == "2022-03", "observed"] = False
    c = fp(unobserved, origin, horizons=(1,))
    assert c.iloc[0]["gap_filled"] == True  # noqa: E712
    context = pipes[-1].calls[0]["df"]
    by_month = dict(zip(context["timestamp"].dt.strftime("%Y-%m"), context["target"]))
    assert np.isclose(by_month["2022-03"], 100.0)
    assert np.isclose(c.iloc[0]["price_pred"], 101.0)


def test_fit_predict_runs_inside_the_rolling_backtest_harness():
    months = _month_grid("2020-01", "2022-06")
    panel = _panel(
        {
            "white_maize_wholesale": [100.0] * len(months),
            "beans_wholesale": [10.0] * len(months),
        },
        months,
    )
    origins = ["2022-04", "2022-05"]
    pipes = []

    def loader(model_id):
        pipe = _BatchPipeline(model_id)
        pipes.append(pipe)
        return pipe

    fp = make_fit_predict(loader=loader)
    score = rolling_backtest(panel, fp, origins, horizons=(1, 2, 3))

    assert len(score) > 0
    assert list(score.columns) == [
        "series", "market_id", "market", "origin", "horizon", "target_month",
        "price_true", "price_pred",
    ]
    assert set(score["series"]) == {"white_maize_wholesale", "beans_wholesale"}
    assert set(score["horizon"]) <= {1, 2, 3}
    assert len(pipes) == 1  # pipeline loaded once across origins
    assert len(pipes[0].calls) == len(origins)  # one batched call per origin


def test_rolling_backtest_forecasts_at_t_unchanged_when_data_after_t_is_corrupted():
    months = _month_grid("2020-01", "2022-09")
    panel = _panel({"maize": [100.0] * len(months)}, months)
    origin = "2022-06"
    fp = make_fit_predict(loader=lambda model_id: _BatchPipeline(model_id))
    clean = rolling_backtest(panel, fp, [origin], horizons=(1, 2, 3))
    dirty = panel.copy()
    dirty.loc[dirty["month"] > origin, "price"] = 9999.0
    dirty_score = rolling_backtest(dirty, fp, [origin], horizons=(1, 2, 3))
    key = ["origin", "horizon", "series", "market_id", "target_month"]
    pd.testing.assert_series_equal(
        clean.set_index(key)["price_pred"].sort_index(),
        dirty_score.set_index(key)["price_pred"].sort_index(),
    )
    assert (clean["price_true"] < 1000).all()


def test_no_market_with_enough_history_returns_an_empty_frame():
    months = _month_grid("2021-01", "2022-06")
    rows = [
        {"series": "maize", "market_id": 1, "market": "A", "month": m,
         "price": 100.0 if i < 6 else None, "observed": i < 6}
        for i, m in enumerate(months)
    ]
    panel = pd.DataFrame(rows)
    pipes = []

    def loader(model_id):
        pipe = _BatchPipeline(model_id)
        pipes.append(pipe)
        return pipe

    fp = make_fit_predict(loader=loader)
    preds = fp(panel, "2022-06", horizons=(1, 2, 3))
    assert preds.empty
    assert list(preds.columns) == [
        "series", "market_id", "horizon", "target_month", "price_pred", "gap_filled"
    ]
    assert pipes[0].calls == []  # no predict call without any context


def test_fit_predict_covers_both_real_series_on_the_real_panel():
    from pathlib import Path

    panel_path = Path("data/processed/panel.parquet")
    if not panel_path.exists():
        pytest.skip("run make data first: the processed panel is missing")
    panel = pd.read_parquet(panel_path)
    fp = make_fit_predict(loader=lambda model_id: _BatchPipeline(model_id))
    preds = fp(panel, "2022-06", horizons=(1, 2, 3))
    assert set(preds["series"]) == {"white_maize_wholesale", "beans_wholesale"}
    assert len(preds) == 27  # 5 maize markets + 4 beans markets, 3 horizons
    assert set(preds["target_month"]) == {"2022-07", "2022-08", "2022-09"}
    assert preds["price_pred"].notna().all()
