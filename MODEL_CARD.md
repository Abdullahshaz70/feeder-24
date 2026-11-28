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
- Heuristic: _TODO_
- **Safety margin below available_mw: _TODO_**

## System
- Total model size: _TODO_
- Full run time (`run.py` on one test folder): _TODO_
