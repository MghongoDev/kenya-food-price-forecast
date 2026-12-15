"""Phase 1: build the spliced wholesale white maize panel.

Public seam for tests: clean_raw, select_series, build_panel, coverage_table.
Design follows ADR 0006 (target series, splice rule) and ADR 0007
(unit normalization 90 KG -> KG, old-to-new market-id map). The spec-driven
key is issue #26; the beans target series is ADR 0010 (issue #25).

The builder is spec-driven: a SeriesSpec carries one series' commodity
legs, unit divisors, market-id map, and panel name. Maize is the first
spec; beans specs join the list in the post-MVP phase (issue #25).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "date", "market", "market_id", "commodity", "unit",
    "pricetype", "currency", "price", "priceflag",
]

# --- target-series constants (ADR 0006/0007) --------------------------------

OLD_COMMODITY = "Maize"                # pre-rename per-kg wholesale series
NEW_COMMODITY = "Maize (white, dry)"   # successor name, priced in 90 KG bags
BAG_KG = 90.0                          # a '90 KG' unit row reports the bag price

# Old wholesale markets were renamed (and re-id'd) in the successor era.
# The faucet-market name maps to the successor market that kept it.
MARKET_MAP = {
    184: (4626, "Kangemi (Nairobi)"),
    186: (5671, "Kibuye (Kisumu)"),
    1850: (5669, "Wakulima (Nakuru)"),
    191: (5672, "Kongowea (Mombasa)"),
    # 185 (Eldoret town) kept its id and name; no remap needed.
}

PRICE_TYPE = "Wholesale"
SERIES_NAME = "white_maize_wholesale"
PANEL_COLUMNS = [
    "series", "market_id", "market", "month", "price", "observed", "source_name",
]
COVERAGE_COLUMNS = [
    "series", "market_id", "market", "first_obs", "last_obs",
    "n_observed", "share", "longest_gap_months",
]

SUPPORTED_UNITS = {"KG": 1.0, "90 KG": BAG_KG}   # unit -> kg divisor


@dataclass(frozen=True)
class SeriesSpec:
    """One target series: both legs, unit divisors, market map, panel name."""

    series_name: str
    old_commodity: str
    new_commodity: str
    price_type: str = PRICE_TYPE
    unit_divisors: dict = field(default_factory=lambda: dict(SUPPORTED_UNITS))
    market_map: dict = field(default_factory=lambda: dict(MARKET_MAP))
    both_eras: bool = True


MAIZE_SPEC = SeriesSpec(
    series_name=SERIES_NAME,
    old_commodity=OLD_COMMODITY,
    new_commodity=NEW_COMMODITY,
)

# Beans target series (ADR 0010, correcting ADR 0006). The old leg is
# Beans in KG; the successor is Beans (rosecoco) in 90 KG bags, divided
# by 90. Beans (dry) is the bags-only old record and is not the target.
BEANS_OLD_COMMODITY = "Beans"
BEANS_NEW_COMMODITY = "Beans (rosecoco)"
BEANS_SERIES_NAME = "beans_wholesale"
BEANS_MARKET_MAP = {
    184: (4626, "Kangemi (Nairobi)"),
    186: (5671, "Kibuye (Kisumu)"),
    1850: (5669, "Wakulima (Nakuru)"),
    191: (5672, "Kongowea (Mombasa)"),
    185: (185, "Eldoret town (Uasin Gishu)"),
}

BEANS_SPEC = SeriesSpec(
    series_name=BEANS_SERIES_NAME,
    old_commodity=BEANS_OLD_COMMODITY,
    new_commodity=BEANS_NEW_COMMODITY,
    market_map=dict(BEANS_MARKET_MAP),
)


def select_series(clean: pd.DataFrame, spec: SeriesSpec = MAIZE_SPEC) -> pd.DataFrame:
    """Keep one spec's two legs, normalize units to KES per kg, and remap
    old market ids to their successor markets. Rows carry unit_in so the
    splice inspection can still tell which naming era a month came from."""
    df = clean.loc[
        clean["commodity"].isin([spec.old_commodity, spec.new_commodity])
        & (clean["pricetype"] == spec.price_type)
    ].copy()
    divisors = df["unit"].map(spec.unit_divisors)
    df = df.assign(unit_in=df["unit"], price=df["price"] / divisors)
    df = df[df["price"].notna()]
    remapped = df["market_id"].map(spec.market_map)
    new_ids = remapped.str[0]
    new_names = remapped.str[1]
    df["market_id"] = new_ids.fillna(df["market_id"])
    df["market"] = new_names.fillna(df["market"])
    return df.reset_index(drop=True)


def clean_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep actual, priced, KES rows. An aggregate-only row is not an observed
    price; 'actual,aggregate' still reports an actual price and stays."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    keep = (
        df["priceflag"].str.contains("actual", na=False)
        & (df["currency"] == "KES")
        & df["price"].notna()
        & (df["price"] > 0)
    )
    df = df.loc[keep, REQUIRED_COLUMNS].reset_index(drop=True)
    return df


def _build_panel_for_spec(raw: pd.DataFrame, spec: SeriesSpec) -> pd.DataFrame:
    """Build one series' monthly spliced grid. Empty when the spec has no
    rows or, with both_eras, no market carries both naming eras."""
    sel = select_series(clean_raw(raw), spec)
    empty = pd.DataFrame(columns=PANEL_COLUMNS)
    if sel.empty:
        return empty

    sel = sel.assign(month=pd.PeriodIndex(sel["date"], freq="M"))
    rank = sel["commodity"].map({spec.new_commodity: 0, spec.old_commodity: 1})
    sel = sel.assign(_rank=rank)

    # canonical market names: successor name wins if a market carries both eras
    names = (
        sel.sort_values("_rank", kind="mergesort")
        .drop_duplicates("market_id")
        .set_index("market_id")["market"]
    )
    # latest market-day observation of each month per leg
    monthly = sel.sort_values("date", kind="mergesort").drop_duplicates(
        ["market_id", "commodity", "month"], keep="last"
    )
    # splice: one row per market-month; the lower rank (successor) survives
    combined = (
        monthly.sort_values(["_rank"], kind="mergesort")
        .drop_duplicates(["market_id", "month"], keep="first")
        .sort_values(["market_id", "month"])
    )
    # keep only markets that hold both naming eras (ADR 0006): one market
    # means one spliceable series, not a half-era fragment
    if spec.both_eras:
        old_have = set(combined.loc[combined["commodity"] == spec.old_commodity, "market_id"])
        new_have = set(combined.loc[combined["commodity"] == spec.new_commodity, "market_id"])
        combined = combined[combined["market_id"].isin(old_have & new_have)]
        if combined.empty:
            return empty

    market_ids = sorted(combined["market_id"].unique())
    months = pd.period_range(combined["month"].min(), combined["month"].max(), freq="M")
    grid = pd.MultiIndex.from_product([market_ids, months], names=["market_id", "month"])
    panel = combined.set_index(["market_id", "month"]).reindex(grid).reset_index()

    panel["market"] = panel["market_id"].map(names)
    panel["observed"] = panel["price"].notna()
    panel["series"] = spec.series_name
    panel["source_name"] = panel["commodity"]
    panel["month"] = panel["month"].astype(str)
    return panel[PANEL_COLUMNS]


def build_panel(
    raw: pd.DataFrame,
    specs: list[SeriesSpec] | None = None,
) -> pd.DataFrame:
    """Build one spliced panel per spec and stack them.

    The grid key is (series, market_id, month): one row is one market-month
    of one series. A single spec, maize by default, reproduces the Phase 1
    panel exactly; several specs are stacked, never merged on market.

    Rules (ADR 0006/0007), per spec:
    - one series per market; the successor commodity name wins any overlapping
      market-month, so the naming switch turns into one continuous series;
    - within a month, the latest market-day observation wins;
    - every market gets the full global monthly range, with observed False and
      a missing price where no actual row exists. Scored months stay missing;
    - with both_eras (default), only markets carrying both naming eras are
      kept: a half-era fragment is not a spliceable series. Set it False to
      build a single-leg panel, which is what the unit-level seam tests do.
    """
    specs = [MAIZE_SPEC] if specs is None else list(specs)
    empty = pd.DataFrame(columns=PANEL_COLUMNS)
    frames = [_build_panel_for_spec(raw, spec) for spec in specs]
    frames = [frame for frame in frames if len(frame)]
    if not frames:
        return empty

    panel = pd.concat(frames, ignore_index=True)
    key = ["series", "market_id", "month"]
    if panel.duplicated(key).any():
        raise ValueError("duplicate panel key (series, market_id, month)")
    return panel[PANEL_COLUMNS]


def coverage_table(
    panel: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Data coverage per series and market over a closed month window.

    Longest gap counts unobserved months strictly between the first and last
    observed month inside the window. Months before the market's first or
    after its last observation do not count as gaps.
    """
    grid = panel.copy()
    if start is not None:
        grid = grid[grid["month"] >= start]
    if end is not None:
        grid = grid[grid["month"] <= end]

    rows = []
    window = sorted(grid["month"].unique())
    window_ord = {}
    for m in window:
        window_ord[m] = int(m[:4]) * 12 + int(m[5:])
    for (series, market_id), g in grid.groupby(["series", "market_id"], sort=False):
        obs = g.loc[g["observed"], "month"]
        if obs.empty:
            continue
        first, last = obs.min(), obs.max()
        obs_ords = sorted(window_ord[m] for m in obs)
        gaps = np.diff(obs_ords) - 1 if len(obs_ords) > 1 else np.array([])
        rows.append({
            "series": series,
            "market_id": int(market_id),
            "market": g["market"].iloc[0],
            "first_obs": first,
            "last_obs": last,
            "n_observed": int(len(obs)),
            "share": len(obs) / len(window),
            "longest_gap_months": int(gaps.max()) if len(gaps) else 0,
        })
    out = pd.DataFrame(rows, columns=COVERAGE_COLUMNS)
    if out.empty:
        return out
    return out.sort_values(["series", "share"], ascending=[True, False]).reset_index(drop=True)


def _splice_plot(panel: pd.DataFrame, specs: list[SeriesSpec], path: Path) -> None:
    """One line per market per series, old name solid and new name dashed.

    The window is 2019-2023 so the 2020/21 switch sits in the middle. Gaps
    and overlaps between the two naming eras stay visible as breaks in the
    line rather than being interpolated.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = panel[(panel["month"] >= "2019-01") & (panel["month"] <= "2023-12")]
    fig, ax = plt.subplots(figsize=(11, 5))
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_i = 0
    for spec in specs:
        sp = window[window["series"] == spec.series_name]
        for _, g in sp.groupby("market_id"):
            g = g.sort_values("month")
            is_new = g["source_name"].eq(spec.new_commodity)
            color = palette[color_i % len(palette)]
            color_i += 1
            label = f"{spec.series_name}: {g['market'].iloc[0]}"
            ax.plot(g.loc[~is_new, "month"], g.loc[~is_new, "price"],
                    color=color, label=f"{label} (old name)")
            ax.plot(g.loc[is_new, "month"], g.loc[is_new, "price"],
                    color=color, linestyle="--", label=f"{label} (new name)")
    ax.set_title("Splice inspection: wholesale beans and white maize KES/kg, 2019-2023")
    ax.set_ylabel("KES per kg")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _write_artifacts() -> dict:
    """Run the Phase 1 pipeline end to end and write the artifacts.

    Writes the interim normalized rows, the processed panel and coverage
    tables, and a splice-inspection plot covering 2019-2023 so the 2020/21
    switch is visible in the middle, not at the edge.

    The panel carries every spec. The maize coverage.csv keeps its
    historical columns and maize-only rows; the beans table is a separate
    file. The panel itself always carries the series column.
    """
    from pathlib import Path

    raw = pd.read_csv(Path("data/raw/food_prices.csv"))
    specs = [MAIZE_SPEC, BEANS_SPEC]
    panel = build_panel(raw, specs)
    sel = pd.concat(
        [select_series(clean_raw(raw), spec) for spec in specs],
        ignore_index=True,
    )
    cov = coverage_table(panel, start="2016-01")
    maize_cov = cov[cov["series"] == SERIES_NAME].drop(columns=["series"])
    beans_cov = cov[cov["series"] == BEANS_SERIES_NAME]

    interim = Path("data/interim")
    processed = Path("data/processed")
    interim.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    sel.to_parquet(interim / "selected_rows.parquet", index=False)
    panel.to_parquet(processed / "panel.parquet", index=False)
    maize_cov.to_csv(processed / "coverage.csv", index=False)
    beans_cov.to_csv(processed / "beans_coverage.csv", index=False)

    _splice_plot(panel, specs, Path("notebooks/splice_inspection.png"))

    splice_window = panel[(panel["month"] >= "2020-07") & (panel["month"] <= "2021-06")]
    return {
        "panel_rows": int(len(panel)),
        "markets": int(panel["market_id"].nunique()),
        "months": int(panel["month"].nunique()),
        "first_month": panel["month"].min(),
        "last_month": panel["month"].max(),
        "observed_share": float(panel["observed"].mean()),
        "interim": str(interim / "selected_rows.parquet"),
        "panel": str(processed / "panel.parquet"),
        "coverage": str(processed / "coverage.csv"),
        "beans_coverage": str(processed / "beans_coverage.csv"),
        "beans_markets": int(panel.loc[panel["series"] == BEANS_SERIES_NAME, "market_id"].nunique()),
        "splice_window_rows": int(len(splice_window)),
    }


if __name__ == "__main__":
    import json

    raw_csv = pd.read_csv("data/raw/food_prices.csv")
    summary = _write_artifacts()
    print(json.dumps(summary, indent=2))

    print("\n== coverage table (2016-01 onward)")
    print(pd.read_csv("data/processed/coverage.csv").to_string(index=False))

    print("\n== beans coverage table (2016-01 onward)")
    print(pd.read_csv("data/processed/beans_coverage.csv").to_string(index=False))

    print("\n== splice window 2020-07 .. 2021-06 (observed rows only)")
    spliced = build_panel(raw_csv)
    win = spliced[
        (spliced["month"] >= "2020-07")
        & (spliced["month"] <= "2021-06")
        & spliced["observed"]
    ]
    print(win["month"].min(), "..", win["month"].max())
    print(win.to_string(index=False))