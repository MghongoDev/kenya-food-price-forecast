# ADR 0012 - Chronos gappy-history context policy and window

## Status

Accepted.

## Context

Chronos-Bolt needs a regular monthly context with no gaps, and the panel
has gaps in every market. Publication lag also leaves the origin month
unobserved in many months. The guide allows either a shorter contiguous
history or light, flagged filling of features only. Shortening the
history throws away months of signal. Filling context months is safe
because the harness still scores observed targets only. A last observed
price carried forward to the origin keeps the forecast horizons aligned
with the origin month.

## Decision

At each origin, build a context per series and market from observed
rows at or before the origin. The context is the trailing 60 months
ending at the origin. Drop leading unobserved months. Fill interior
gaps with a straight line on the log price between the observed months
on each side. Carry the last observed log price forward to the origin.
Mark each prediction row with gap_filled, true when any month in its
context was filled. Abstain and return no rows when the window holds
fewer than 12 observed months. The point forecast is the median (0.5)
quantile. Filling touches context only; scoring stays on observed
targets only in the harness.

## Consequences

The context is regular monthly and ends at the origin, so Chronos step h
maps to target month t+h. No future data enters the context. Filled
markets stay visible through the flag, so the results write-up can count
them. The 60-month window bounds compute and covers five years of
seasonal history; the 12-month minimum excludes too-thin histories. A
change to the window, the fill rule or the minimum requires a new ADR
and rerun of the Chronos results.
