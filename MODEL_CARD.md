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

## Task A — Trip risk (Hamza; forecast-load feature by Shahzad)
A seven-leaf LightGBM uses feeder metadata, block weather, calendar, up to seven preceding days of load, voltage and trip starts, and the **day-ahead Task B forecast for the target block** as a share of feeder capacity (block mean, block peak, and peak minus the same block's 7-day history). In training the forecast is out-of-fold (each month predicted by the Task B recipe fitted on the other months), so it is as noisy as the real test-time forecast; at test time the shipped Task B model supplies it. Training uses observed weather as a proxy for forecasts. Complaints: training rows come from the archive and include complaints caused by the block's own trip (same-row AUC 0.88, a leak), while test rows are a midnight snapshot; the leak-free equivalent (previous evening's archive value, AUC 0.59–0.65 alone) gave no measurable validation gain and was omitted.

Four expanding chronological folds (July 2025–May 2026, 52,740 blocks) gave ROC-AUC **0.7613** and F1 **0.2640** (without the forecast feature: 0.7580 / 0.2580; equal or better in every fold). The F1 cut-off of **0.12365707** was locked from these folds before scoring June. On that holdout, ROC-AUC was **0.8010** and F1 **0.3756** (without the forecast feature: 0.7864 / 0.3624). The feeder/block historical-rate baseline scored **0.7324** and **0.3067** respectively.

The final fit used 75,480 blocks. The saved model is 65,257 bytes. Reproduce: `python -m task_a.train`.

## Task B — Demand forecast (Shahzad)
- Model: average of two LightGBM regressors (Huber loss, 500 trees each): one predicts
  MW directly, one predicts MW ÷ the feeder's 7-day mean. 30 features: feeder identity, feeder × hour, calendar, target-hour weather, temperature
  change vs 24 h earlier, feeder metadata, and **day-ahead** load history only: same
  hour 1/2/3/7 days earlier, same-hour 7-day mean/max, previous-day mean/max, 7-day
  mean/std. Every load feature for day D uses loads up to 23:00 of D-1 and at most 7
  days back, exactly what a test window provides. Shed and pick-up hours are nulled in
  history for train and test alike. One feature builder serves train and test.
  Training target excludes shed, pick-up and trip-outage hours (metered load there is
  below true demand).
- Validation: **honest day-ahead backtest** (`python -m core.backtest_demand`: 19
  held-out days rebuilt as test-style windows, 13,758 feeder-hours, truth = clean
  demand) **RMSE 0.4681 MW** (single L2 model on the same protocol: 0.491; Huber,
  ratio target, larger trees and ensembles compared on this backtest only).
  45-day holdout RMSE 0.4661 MW, R² 0.9385 (same-hour 7-day mean baseline 0.955).
- Correction made during the day: the first version used rolling means that included
  same-day hours. It reported RMSE 0.631, but the day-ahead backtest gave **1.033**
  (0.661 after the fix, with trip hours still in the truth).
- Model size 3.19 MB; training and validation took 91 s.

## Task C — Shedding plan (Shafique)
- **Whole-day beam search** per station (`plan_beam`, width 16) over all feeder subsets
  (critical feeders never shed). Each hour is costed like the replay: shed load ×
  priority weight, +15 per rule-5/6 breach (**charges, not bans**), and a predicted
  overload (forecast draw incl. restoration pick-up > `available_mw × (1 − margin)`)
  costs the whole station plus a share for its size, so excess is still cut when the
  margin is unreachable. The 16 cheapest partial day-plans survive each hour, so a
  shed now is judged by its later pick-up surge and used-up allowances. The original
  hour-by-hour planner (`planner="greedy"`, also the only hard-cap mode) is kept.
- Validation (`python -m task_c_mvp.validate_softcaps`): forecaster trained before
  June, real June demand, supply = 80/90/100/110% of prior-week typical load (×0.85
  from 17:00; 80% added because real test supply covers a median 94% and p10 74% of
  demand). Hard vs soft caps × margins 0–15%, chosen on June 1–15, reported on June 17–29.
  Beam vs greedy: `python -m task_c_mvp.validate_beam` (same protocol).
- **Chosen: beam search, soft caps, safety margin 7.5%** (7.5% chosen with both the old
  and new Task B forecaster; 5–10% all within 5%, so not a knife-edge). With the
  previous Huber forecaster, June 17–29 holdout cost: **78,251** (beam) vs 81,105 (greedy,
  soft) vs 180,565 (greedy, hard caps, 0%) vs **547,016** shedding nothing (−86%).
  Beam also wins on the selection days (110,657 vs 115,257).

- With feeder/hour identity added, the default beam scored 76,273 on the same June replay and 69,205 in April. The experimental forecast-error policy scored 71,947 and 73,063 respectively. The April regression keeps it opt-in.
- The 7.5% margin was fixed before the feeder-identity change. With the new forecaster
  the June selection days favour 5% by 1.7% (109,264 vs 111,186), which is within
  noise, so the margin was not re-tuned.

## System
- Both packaged models total **3.25 MB** (3,254,064 bytes); the optional C calibration adds 49,632 bytes.
- Full run (`python run.py --input data/test --out submission/`, all 15 windows, A+B+C)
  **16.3 s** wall time including Python startup, on a Windows laptop.
- Overfitting checks: Task B new vs submitted model on 4 separate periods, each
  trained only on earlier data: −6.0% (Jul–Aug 2025), −6.8% (Sep–Oct 2025), −4.2%
  (Dec–Jan), −4.3% (May–Jun 2026) RMSE. Feeder identity on top of that, same protocol
  (checked independently by Shahzad): −3.2% (Jul–Aug), −4.1% (Sep–Oct), −2.3%
  (Dec–Jan), −0.3% (Mar–Apr), −0.1% (May–Jun), never worse. Task A AUC 0.74–0.79 on all 5 forward
  periods; locked cut-off within ~0.01 F1 of each period's best in 4 of 5. Nothing was
  tuned on the leaderboard.
- MVP: React frontend + local FastAPI backend (`backend/`) that loads the same models
  once, shows forecast / trip risk / shedding plan per station and day, and downloads
  `submission_a/b/c.csv` (verified identical to `run.py` by `backend/verify.py`).
