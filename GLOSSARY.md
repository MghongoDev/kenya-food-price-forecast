# Glossary

The words this project uses, in plain meaning only. How the code builds each thing lives next to the code.

## Core objects

**Market**
A named trading location in the WFP Kenya price data. Each market has a fixed id and coordinates.

**Month**
The calendar month a price observation belongs to. Prices arrive as market-day dates; the panel groups them by month.

**Price series**
One market, one commodity, one unit, one price type (retail or wholesale), tracked month by month. A single series never mixes two of any of these.

**Panel**
The table that holds every selected price series. One row per market, commodity, and month.

**Observed**
True when the data source recorded an actual price for that series and month. False when the month is missing or the row came from aggregate data. Scoring uses observed rows only.

**Aggregate row**
A price row published with a flag of aggregate rather than actual. Aggregate rows are excluded from scoring.

**Splice**
The join of an old-name series with its new-name successor for the same market, unit, and price type. For maize the switch is a rename; for beans it is a variety change, and the level shift at the switch is expected (ADR 0010). After the join, it counts as one series.

**Beans wholesale series**
The beans target: the old per-kg leg `Beans` (Wholesale, KG) spliced to `Beans (rosecoco)` (Wholesale, 90 KG, divided by 90) per market. Four markets splice after the ADR 0007 map: Eldoret (185), Kangemi/Nairobi (4626), Kibuye/Kisumu (5671), and Wakulima/Nakuru (5669). Mombasa (191 to 5672) is excluded because the successor has no rows there. `Beans (dry)` is the bags-only old record, not the old leg.

**Variety change**
A change in the crop variety behind a price series. The beans switch from
the old per-kg Beans to Beans (rosecoco) 90 KG crosses one, so a level shift
at the splice is expected (ADR 0010).

**Publication lag**
The gap between the month a price was observed and the month it became available. The latest actual data currently reaches about one month back.

## Forecasting

**Forecast origin (t)**
The month a forecast is made from. Only data at or before t may feed features.

**Horizon (h)**
How far ahead the forecast predicts, in months. The MVP scores h = 1, 2, and 3.

**Target**
Log price change: the log price at t+h minus the log price at t. Reported back in KES.

**Backtest**
A replay of the forecasting problem on past data. The rolling-origin form steps the origin forward month by month and scores each step on observed months only.

**Baseline**
A simple rule that any model must beat to earn its complexity: naive, seasonal naive, and seasonal mean change.

**Zero-shot forecast**
A forecast from a pretrained time-series model that was not trained on the panel. Chronos runs this way in the optional Phase 6 comparison (ADR 0012).

**Context window**
The trailing months of observed history passed to Chronos at an origin. Here the last 60 months ending at the origin (ADR 0012).

**Gap fill**
Filling unobserved months in a Chronos context so the series is regular monthly. Interior gaps take a straight line on the log price; trailing months carry the last observed price forward to the origin. Each prediction row carries a gap flag (ADR 0012).

## Alerts and intervals

**Spike**
A price rise of at least 15 percent in the forecast month compared with the origin month. The threshold was lowered from 20 percent after the base-rate check (issue #9); the original 20 percent is the guide's starting definition.

**Alert rule**
A fixed rule that turns a forecast into alert or no alert at each origin and horizon.

**False alarm**
An alert fired but no spike followed.

**Missed spike**
A spike happened and no alert fired.

**Data coverage**
The share of months in a window where a series has observed values. Used to select markets.

**Interval coverage**
The share of scored forecasts whose stated 80 percent interval contains the observed price. Watch the name: this word collides with data coverage, and they measure different things.

**Interval half-width**
The distance added on either side of the point forecast on the log scale, set by conformal calibration.

**Precision (alert)**
Of all alerts fired, the share that were followed by a spike. High precision means few false alarms.

**Recall (alert)**
Of all spikes that happened, the share that were preceded by an alert. High recall means few missed spikes.

**Alert outcome**
One of four results at a (market, origin, horizon): TP (alert fired, spike followed), FP (alert fired, no spike — false alarm), FN (no alert, spike happened — missed spike), TN (no alert, no spike).

**Lead time**
How many months before a spike the alert fired. With per-horizon alert rules, the lead time is the horizon of the true positive.

**Naive momentum rule**
A baseline alert that fires when the price already rose more than 10% last month (price[t-1] >= 1.1 * price[t-2]). The comparison point for whether the model alert earns its complexity.
