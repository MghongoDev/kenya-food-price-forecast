# ADR 0011 - Report beans as a weaker, short-era result beside maize

## Status

Accepted.

## Context

The beans run is short and irregular: four spliceable markets, a new-variety
era of 16 to 31 observed months per market, and an uneven n by forecaster.
Over that window the naive forecast beats LightGBM at h1 and h3, and the
model is ahead only at h2 by a narrow margin. Pooled interval coverage is
near nominal, but the drought h3 cell is below nominal on 17 observations.

## Decision

Report beans as a weaker, short-era result beside maize, not as a second
strong result. Do not present the model as beating naive on beans. Where an
alert precision is reported, state the false-alarm and missed-spike counts
next to it, because the event counts are small enough that a few months move
precision materially.

## Consequences

The README and the case study present beans with its counts and caveats, not
a second headline. The dashboard labels beans as a short-era series. A
production beans alert requires recalibration on a longer new-variety
history before a threshold is chosen.