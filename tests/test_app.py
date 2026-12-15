"""Phase 5 dashboard-app tests (issue #14).

The seam is the fan-chart builder: given a panel and forecasts frame,
produce a matplotlib figure with the observed line, forecast points,
and interval bands per horizon. The backtest tables are covered by a
helper that filters the pooled metrics and coverage to one series.
"""
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from app import make_fan_chart, _alert_summary, _commodity_markets, _backtest_tables


def _panel():
    return pd.DataFrame([
        {"market_id": 1, "month": "2022-01", "price": 100.0},
        {"market_id": 1, "month": "2022-02", "price": 110.0},
        {"market_id": 1, "month": "2022-03", "price": 105.0},
        {"market_id": 2, "month": "2022-01", "price": 50.0},
    ])


def _forecasts():
    return pd.DataFrame([
        {"market_id": 1, "origin": "2022-01", "horizon": 1,
         "target_month": "2022-02", "price_pred": 108.0,
         "lower": 95.0, "upper": 120.0},
        {"market_id": 1, "origin": "2022-01", "horizon": 2,
         "target_month": "2022-03", "price_pred": 106.0,
         "lower": 92.0, "upper": 118.0},
        {"market_id": 2, "origin": "2022-01", "horizon": 1,
         "target_month": "2022-02", "price_pred": 52.0,
         "lower": 48.0, "upper": 56.0},
    ])


def test_fan_chart_returns_a_figure():
    fig = make_fan_chart(_panel(), _forecasts(), market_id=1)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_fan_chart_filters_to_the_selected_market():
    fig = make_fan_chart(_panel(), _forecasts(), market_id=1)
    ax = fig.axes[0]
    # one observed line + two horizons x (band + pred line) = 5 artists
    # market 2's forecast must not appear
    assert len(ax.lines) == 3  # observed + 2 pred lines
    assert len(ax.collections) == 2  # 2 interval bands
    plt.close(fig)


def test_fan_chart_handles_a_market_with_no_forecasts():
    fig = make_fan_chart(_panel(), _forecasts(), market_id=99)
    ax = fig.axes[0]
    assert len(ax.lines) == 1  # observed only
    plt.close(fig)


def test_commodity_markets_filters_to_the_selected_series():
    df = pd.DataFrame([
        {"series": "white_maize_wholesale", "market_id": 185, "market": "Eldoret"},
        {"series": "white_maize_wholesale", "market_id": 5672, "market": "Mombasa"},
        {"series": "beans_wholesale", "market_id": 185, "market": "Eldoret"},
        {"series": "beans_wholesale", "market_id": 4626, "market": "Kangemi"},
    ])
    out = _commodity_markets(df, "beans_wholesale")
    assert set(out["market_id"]) == {185, 4626}
    assert "Mombasa" not in set(out["market"])


def _series_panel():
    return pd.DataFrame([
        {"series": "white_maize_wholesale", "market_id": 1, "month": "2022-01", "price": 100.0},
        {"series": "beans_wholesale", "market_id": 1, "month": "2022-01", "price": 20.0},
    ])


def _series_forecasts():
    return pd.DataFrame([
        {"series": "white_maize_wholesale", "market_id": 1, "origin": "2022-01",
         "horizon": 1, "target_month": "2022-02", "price_pred": 110.0,
         "lower": 95.0, "upper": 120.0},
        {"series": "beans_wholesale", "market_id": 1, "origin": "2022-01",
         "horizon": 1, "target_month": "2022-02", "price_pred": 22.0,
         "lower": 18.0, "upper": 26.0},
    ])


def test_fan_chart_filters_to_the_selected_series():
    fig = make_fan_chart(_series_panel(), _series_forecasts(),
                        market_id=1, series="beans_wholesale")
    ax = fig.axes[0]
    # observed + one forecast line = 2 lines, one interval band
    assert len(ax.lines) == 2
    assert len(ax.collections) == 1
    plt.close(fig)


def _alerts():
    return pd.DataFrame([
        {"series": "white_maize_wholesale", "market_id": 1, "origin": "2022-01",
         "horizon": 1, "outcome": "TP", "alert_fired": True},
        {"series": "white_maize_wholesale", "market_id": 1, "origin": "2022-02",
         "horizon": 1, "outcome": "FP", "alert_fired": True},
        {"series": "beans_wholesale", "market_id": 1, "origin": "2022-01",
         "horizon": 1, "outcome": "TP", "alert_fired": True},
        {"series": "beans_wholesale", "market_id": 1, "origin": "2022-02",
         "horizon": 1, "outcome": "TN", "alert_fired": False},
    ])


def test_alert_summary_separates_series():
    summary = _alert_summary(_alerts(), 1, "beans_wholesale")
    assert (summary["tp"], summary["fp"], summary["fn"], summary["tn"]) == (1, 0, 0, 1)
    assert summary["precision"] == 1.0
    assert summary["latest"]["origin"] == "2022-02"


def test_backtest_tables_filters_to_the_selected_series():
    metrics = pd.DataFrame([
        {"period": "all", "market": "ALL", "series": "white_maize_wholesale",
         "horizon": 1, "n": 30, "mae_kes": 6.0, "wape": 0.1, "mase": 0.3,
         "forecaster": "naive"},
        {"period": "all", "market": "ALL", "series": "beans_wholesale",
         "horizon": 1, "n": 17, "mae_kes": 13.0, "wape": 0.09, "mase": 0.29,
         "forecaster": "naive"},
    ])
    coverage = pd.DataFrame([
        {"period": "all", "market": "ALL", "series": "white_maize_wholesale",
         "horizon": 1, "n": 30, "coverage": 0.8, "width_kes": 40.0, "nominal": 0.8},
        {"period": "all", "market": "ALL", "series": "beans_wholesale",
         "horizon": 1, "n": 17, "coverage": 0.83, "width_kes": 47.0, "nominal": 0.8},
    ])
    m, c = _backtest_tables(metrics, coverage, "beans_wholesale")
    assert set(m["series"]) == {"beans_wholesale"}
    assert set(c["series"]) == {"beans_wholesale"}
    assert len(m) == 1 and len(c) == 1
    m2, c2 = _backtest_tables(metrics, coverage, "white_maize_wholesale")
    assert set(m2["series"]) == {"white_maize_wholesale"}
    assert set(c2["series"]) == {"white_maize_wholesale"}
