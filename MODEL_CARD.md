# MODEL_CARD — FEEDER-24 (Team)

> Keep this to ~half a page total. Each lane fills its own section as you go.
> Required by the rules: data prep, validation + results, model choices & tuning,
> classification cut-off, shedding safety margin, model size, full run time.

## Data preparation (shared — Shahzad)
- **Timezone:** `meter_readings.ts` is UTC → `ts_local = ts + 5h` (PKT). All other
  files already PKT. Done in `core/load.py`.
- **Unit bug (kW vs MW):** 7 feeders (incl. F15, which reads ~2100 then ~2.1 after a
  meter swap) report kW. No feeder capacity > 11 MW, so `load > 50 → ÷1000`.
- **Offline hours:** `load==0 & voltage_kv==0` (7.1% of rows) = feeder off / dropped
  link → load nulled (kept as `offline` flag), excluded from the demand target.
- **Outliers:** after unit fix, `load > 2.5× capacity` (16 rows) → nulled.
- **Duplicates:** duplicate `(feeder_id, ts)` → averaged.
- **Demand reconstruction (Task B target):** hours in `shedding_log`, and the first
  hour after each shed block (pick-up spike `demand×(1+0.12k)`), are nulled so the
  model learns clean baseline demand (the Task C replay re-adds pick-up itself).

## Task A — Trip risk (Hamza)
A seven-leaf LightGBM uses feeder metadata, block weather, calendar, and up to seven preceding days of load, voltage and trip starts. Training uses observed weather as a proxy for forecasts. A previous-evening complaint count gave no measurable validation gain and was omitted.

Four expanding chronological folds (July 2025–May 2026, 52,740 blocks) gave ROC-AUC **0.7580** and F1 **0.2580**. The F1 cut-off of **0.13096688593018696** was locked before scoring June. On that holdout, ROC-AUC was **0.7864** and F1 **0.3624**. The feeder/block historical-rate baseline scored **0.7324** and **0.3067** respectively.

The final fit used 75,480 blocks. The saved model is 61,699 bytes. Median Task A inference was 0.26 s per window after shared hourly feature construction.

## Task B — Demand forecast (Shahzad)
- Model: average of two LightGBM regressors (Huber loss, 500 trees each): one predicts
  MW directly, one predicts MW ÷ the feeder's 7-day mean. 28 features: calendar, target-hour weather, temperature
  change vs 24 h earlier, feeder metadata, and **day-ahead** load history only: same
  hour 1/2/3/7 days earlier, same-hour 7-day mean/max, previous-day mean/max, 7-day
  mean/std. Every load feature for day D uses loads up to 23:00 of D-1 and at most 7
  days back, exactly what a test window provides. Shed and pick-up hours are nulled in
  history for train and test alike. One feature builder serves train and test.
  Training target excludes shed, pick-up and trip-outage hours (metered load there is
  below true demand).
- Validation: **honest day-ahead backtest** (`python -m core.backtest_demand`: 19
  held-out days rebuilt as test-style windows, 13,758 feeder-hours, truth = clean
  demand) **RMSE 0.474 MW** (single L2 model on the same protocol: 0.491; Huber,
  ratio target, larger trees and ensembles compared on this backtest only).
  45-day holdout RMSE 0.472 MW, R² 0.937 (same-hour 7-day mean baseline 0.955).
- Correction made during the day: the first version used rolling means that included
  same-day hours. It reported RMSE 0.631, but the day-ahead backtest gave **1.033**
  (0.661 after the fix, with trip hours still in the truth).
- Model size 2.3 MB; train time ~50 s.

## Task C — Shedding plan (Shafique)
- Hourly, evaluate all feeder subsets at each station (critical feeders never shed).
  Keep forecast draw, including restoration pick-up, under `available_mw × (1 − margin)`
  at the least weighted lost MW; if impossible, minimize the excess. Rules 5/6 are
  modelled as the brief states, **a 15/hour charge, not a ban** (`soft_caps`), so a
  feeder can stay off longer when that is cheaper than an overload that trips the
  whole station. Stations with more than 12 switchable feeders use a bounded greedy search.
- Validation (`python -m task_c_mvp.validate_softcaps`): forecaster trained before
  June, real June demand, supply = 80/90/100/110% of prior-week typical load (×0.85
  from 17:00; 80% added because real test supply covers a median 94% and p10 74% of
  demand). Hard vs soft caps × margins 0–15%, chosen on June 1–15, reported on June 17–29.
- **Chosen: soft caps, safety margin 7.5%** (same choice with the old and new Task B
  forecaster). With the shipped forecaster: holdout cost **81,105** vs **180,565** for
  the earlier default (hard caps, 0%) and **547,016** for shedding nothing (−55% and
  −85%); overloaded station-hours 154 vs 723 vs 2,109.

## System
- Both packaged models total **2.38 MB** (2,379,682 bytes).
- Full run (`python run.py --input data/test --out submission/`, all 15 windows, A+B+C)
  **9.1 s** wall time including Python startup, on a Windows laptop.
- MVP: React frontend + local FastAPI backend (`backend/`) that loads the same models
  once, shows forecast / trip risk / shedding plan per station and day, and downloads
  `submission_a/b/c.csv` (verified identical to `run.py` by `backend/verify.py`).
