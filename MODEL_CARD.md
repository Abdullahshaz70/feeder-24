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
- Model: _TODO_
- Validation (time-based CV) + ROC-AUC / F1: _TODO_
- **Classification cut-off (chosen before any test score): _TODO_**

## Task B — Demand forecast (Shahzad)
- Model: LightGBM regressor, 24 features (calendar, weather, feeder metadata, causal
  lag/rolling load: lag_24/168, roll_mean_24/72, recent_mean_48, hour-of-day mean,
  feeder mean). Unified train/test feature builder → train/inference parity.
- Validation (time-based, last 45 days held out): **RMSE 0.631 MW, R² 0.889**
  vs hour-of-day-mean baseline RMSE 1.258. Training rows: 385,935.
- Model size 3.5 MB; train time ~35 s.

## Task C — Shedding plan (Shafique)
- Hourly, evaluate all eligible feeder subsets at each station. Minimize weighted lost MW within the supply budget, include restoration pick-up, keep critical feeders on, and enforce 2 consecutive / 6 daily scheduled hours. When the margin is infeasible, minimize predicted excess. At zero supply with positive critical demand, preserve the scheduled-outage allowance. Stations with more than 12 switchable feeders use a bounded greedy search.
- Safety margin **0%** had the lowest replay cost among seven margins (0–15%) on eight June selection dates. A separate forecaster trained before June supplied historical predictions. Seven later June dates, five stations and three simulated supply profiles gave **105,359.44** cost versus **343,040.96** for shedding nothing (69.3% lower). Supply was synthesized from the previous week's same-hour loads. On holdout, 75.1% of demand was observed after cleaning and the remainder used prior-week estimates. Observed weather substitutes for historical forecasts.

## System
- Both packaged models total 3,659,361 bytes.
- Full CLI run on all 15 supplied windows took 12.3 s wall time on Shafique's Windows machine, including Python startup.

### Task A validation results · Hamza · 28 November 2026

A seven-leaf LightGBM uses feeder metadata, block weather, calendar, and up to seven preceding days of load, voltage and trip starts. Training uses observed weather as a proxy for forecasts. A previous-evening complaint count gave no measurable validation gain and was omitted.

Four expanding chronological folds (July 2025–May 2026, 52,740 blocks) gave ROC-AUC **0.7580** and F1 **0.2580**. The F1 cut-off of **0.13096688593018696** was locked before scoring June. On that holdout, ROC-AUC was **0.7864** and F1 **0.3624**. The feeder/block historical-rate baseline scored **0.7324** and **0.3067** respectively.

The final fit used 75,480 blocks. The saved model is 61,699 bytes. Median Task A inference was 0.26 s per window after shared hourly feature construction.
