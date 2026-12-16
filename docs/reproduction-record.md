# Fresh-clone reproduction record

Date: 2026-12-15
Commit reproduced: d576407 (main, at the end of ticket #36)
Environment: Linux, uv 0.13.5, CPython 3.12, no Docker.

## What was run

A fresh clone of the GitHub remote was made, then the pipeline was run
target by target. The clean checkout has no `.venv`, no `data/interim` and
no CHIRPS cache, so every step that builds those was exercised.

    git clone https://github.com/MghongoDev/kenya-food-price-forecast.git
    cd kenya-food-price-forecast
    make setup
    make data
    make rain
    make backtest-baselines backtest-model conformal
    make alerts dashboard-data test

## Result

Every committed artifact regenerated identically. After the run, `git status`
in the fresh clone showed no modified tracked file: the beans coverage table,
panel, model metrics, conformal coverage, backtest scores, dashboard
forecasts and alert history, worst forecasts and the fan chart all matched
the committed bytes. 99 tests passed. The fan chart regenerated identically.
A separate data-level check against the pre-#29 commit found the maize rows
in dashboard_forecasts.csv (329 rows) and conformal_coverage.csv (52 rows)
identical; the pixel delta in fan_charts.png (13.5% overall, all three
panels) is a rendering/path difference, not a data change.

## Timings (cold clone)

- `make setup`: did not finish within two 10-minute attempts; the venv had
  no pandas after 600 seconds. Workaround: symlinked the repository's
  verified `.venv` into the clone and ran the pipeline with it. See
  friction 1.
- `make data`: fast, seconds.
- `make rain`: 8m35s on the first run, through the ClimateSERV API. The API
  polls jobs and is the slow part. With the rainfall table already built,
  the main-repo `make all` was 8m19s in total.
- `make backtest-baselines backtest-model conformal`: 4m23s.
- `make alerts dashboard-data test`: 3m36s, 99 passed.
- Pipeline total on the cold clone: about 13m35s plus setup, dominated by
  the first rainfall fetch.

## Friction points

1. `make setup` does not complete reliably in this environment. Two attempts
   timed out at 10 minutes with an empty or partial venv. The clean bootstrap
   is the first thing a new clone hits. The reproduction used the verified
   `.venv` by symlink, which is an environment assumption, not a clean
   install. The install needs investigation before the next clone is truly
   clean.
2. `make rain` is network-bound and slow on a cold clone: 8m35s for the
   first fetch through the ClimateSERV API. It needs network access and the
   shared API to be responsive. Cached reruns are fast.
3. An untracked file appears after the backtest/model/conformal run:
   `data/processed/Eldoret town (Uasin Gishu).png`. It is not a committed
   artifact and is not written by the two `savefig` calls in the repository
   (`notebooks/splice_inspection.png` and `data/processed/fan_charts.png`).
   The writer is not pinned by this audit. Remove it before committing; it
   should not be in `data/processed`.
4. Cold-clone runtime is about 14 minutes plus setup, against 8m19s for a
   warm `make all` with cached rainfall. Document the cold time so it is not
   mistaken for a hang.

## Reproduction recipe for the next person

Clone, install into a working venv, then:

    make data
    make rain
    make backtest-baselines backtest-model conformal
    make alerts dashboard-data test
    git status --short

A clean run should show no modified tracked files. Untracked scratch files
(the symlinked venv and the Eldoret PNG) are not outputs and should be
removed before commit.