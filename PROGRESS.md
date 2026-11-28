# FEEDER-24 — Progress Tracker

Tick a box when it's **done and verified**. Each step says *how to know it's done*.
Status legend: ✅ done · 🔄 in progress · ⬜ not started.

---

## PHASE 0 — Setup (everyone, ~once)
- [x] ✅ Repo created, public, 3 lane branches — https://github.com/Abdullahshaz70/feeder-24
- [x] ✅ READMEs + CONTRACT written
- [ ] ⬜ Each teammate cloned, unzipped data into `data/`, `pip install -r requirements.txt`
  - *Done when:* `python -X utf8 -c "from core.load import load_folder; print(load_folder('data/test')['feeders'].shape)"` prints `(40, 9)`.

---

## PHASE 1 — Data Core  (Abdullah Shahzad)  ✅ DONE
- [x] ✅ `load_folder()` cleans data (UTC→PKT, kW→MW, offline rows, dedup, outliers)
  - *Verified:* `max load_mw` ≈ 13 (not 11,000); 32,218 offline rows masked.
- [x] ✅ `build_features()` — unified train/test hourly features
  - *Verified:* builds without error, 385,935 train rows × 32 cols.
- [x] ✅ MODEL_CARD "Data preparation" section filled.

## PHASE 2 — Task B Demand  (Abdullah Shahzad)  ✅ DONE
- [x] ✅ `train_demand.py` trains + saves `core/models/demand.pkl`
  - *Verified:* `VALIDATION RMSE=0.631 MW  R²=0.889` (baseline 1.258).
- [x] ✅ `predict_demand()` → valid `submission_b.csv`
  - *Verified:* 14,400 rows, 0 nulls, 0 negatives, mean 3.33 MW.
- [x] ✅ MODEL_CARD "Task B" section filled.
- [ ] ⬜ *(optional)* squeeze more accuracy / feature tuning — **low priority, don't over-tune.**

---

## PHASE 3 — Task A Trip Risk (Hamza Zeeshan) ✅ DONE — merged into main
- [x] ✅ Hamza verified the environment, all 17 local CSVs, and the shared feature builder. All 2,400 test blocks have six hourly rows.
- Validation in progress on `lane/hamza-task-a`. Each forecast uses a seven-day history ending at midnight. Training complaint counts change within a day, while the test snapshot repeats across all four blocks.
- [x] ✅ Build block-level training frame from `task_a_labels.csv` + aggregated features + trip history.
- [x] ✅ Train LightGBM classifier → `task_a/models/trip.pkl`.
- [x] ✅ Pick F1 cut-off on time-based CV **before any scoreboard** (write it in MODEL_CARD).
- [x] ✅ `predict_trip(data, feats)` → valid `submission_a.csv` (2,400 rows, trip_prob∈[0,1]).
  - *Done when:* CV ROC-AUC + F1 reported in MODEL_CARD and submission validates.


## PHASE 4 — Task C Shedding + MVP  (Abdullah Shafique)  🔄 Planner and CLI verified
- [x] ✅ Pull `main`, confirm `predict_demand(data)` runs on his machine.
- [x] ✅ `make_plan()` hourly subset optimizer (priority_weight×demand, critical-safe, 2h/6h caps, pick-up).
- [x] ✅ Replay simulator to tune `safety_margin`; beat the "shed nothing" cost.
- [x] ✅ `run.py` entry point → writes all 3 submission CSVs from a folder.
- Verified on all 15 windows: 2,400 / 14,400 / 14,400 rows with template IDs and columns. The packaged submission schedules 2,461 feeder-hours off and zero critical-feeder shutoffs. Its longest scheduled outage is 4 consecutive hours and its highest daily total is 13 hours for one feeder. Both exceed the penalty thresholds of 2 consecutive hours and 6 daily hours. A shuffled single-window folder also passed. Held-out simulated replay cost fell 69.3% versus shedding nothing.
- Windows QA passed all 16 Task C and runner tests. Independent checks covered 500 replay cases and 120 exhaustive station-day planner comparisons. All 15 windows reproduced their predictions when shuffled and renumbered. A 300-window, 288,000-row planner run matched the expected schedule. A locked second CSV rolled back the export; retry succeeded. Re-running historical validation selected 0% margin and reproduced the 69.3% simulated holdout improvement.
- [ ] ⬜ Streamlit MVP: pick station+day, show forecast/risk/plan, download 3 CSVs.
  - *Done when:* `python run.py --input data/test --out outputs/` makes 3 valid CSVs and the app runs.

---

## PHASE 5 — Integration & Submit  (whole team, ~16:00–17:45)
- [x] ✅ Tasks A, B and C integrated on `main` at `ca78857`. The verified CLI produced 2,400 / 14,400 / 14,400 rows on `data/test`.
- [ ] ⬜ MVP demo rehearsed (a judge will watch it run).
- [ ] ⬜ MODEL_CARD complete (all sections, model size, full run time).
- [ ] ⬜ Submit 3 CSVs via Classroom form (≤6 submits, last counts — submit sparingly).
- [ ] ⬜ Submit code zip + MODEL_CARD.md.

---

### What to do RIGHT NOW
1. **Shahzad:** core + Task B done. Help integrate the verified CLI and models into the demo.
2. **Hamza:** Task A is complete on main. The trained model is included and ready for MVP integration.
3. **Shafique:** Task C and CLI verified on the Shafique branch. Dashboard handoff is pending.

## Hamza's verified Task A handoff · 28 November 2026

- [x] Built 75,480 labeled blocks after the seven-day warm-up. Each day uses only meter readings and trip starts before local midnight.
- [x] Selected the seven-leaf LightGBM without complaints across four forward folds. Locked the F1 threshold at 0.13096688593018696 before evaluating June. June ROC-AUC was 0.7864 and F1 was 0.3624.
- [x] Generated 2,400 valid predictions in sample order, including 323 positive flags. All 15 windows reproduced the batch output exactly when loaded alone with shuffled rows and new window IDs. Three regression checks passed.
- [x] Replayed one historical day as a fresh window. All 38 candidate features matched across the 160 feeder-block rows when supplied the same weather.
- **MVP integration** — The training and inference source is on `lane/hamza-task-a`. The verified model is local to Hamza's checkout. On a fresh checkout, run `python task_a/train.py` once with the organizer's training files before the demo. At demo time call `task_a.model.predict_trip(data, feats)` with the shared loader and hourly features.

**Model handoff update:** The verified classifier is now packaged at `task_a/models/trip.pkl`. A fresh checkout can run inference immediately after dependency and input-data setup. Training is optional.

## Pre-submission audit · Shahzad · 28 Nov 14:58
- [x] **Task B fixed (core/features.py):** features now use only data up to the previous midnight (≤7 days), exactly like a test window. Honest day-ahead RMSE **1.033 → 0.661 MW** (`python -m core.backtest_demand`). Model retrained.
- [x] **Task C improved (task_c_mvp/plan.py):** rules 5/6 treated as 15/hour charges (`soft_caps=True`) + 7.5% safety margin. June holdout replay cost **194,320 → 83,800** (`python -m task_c_mvp.validate_softcaps`). Hard-cap mode still available (`soft_caps=False`) and still tested.
- [x] **MVP:** added CSV download (backend `GET /submissions/{file}` + A/B/C buttons in the header); `/models` reads metrics from the saved model; offline `demo.json` regenerated from the new models.
- [x] All tests pass: Task A (3), Task C (16), `backend/verify.py` (downloads identical to `run.py`), frontend production build.
- [x] Submission files regenerated and checked against the organizer templates.

## Score push · Shahzad · 28 Nov ~15:45 (leaderboard was A 11.28 / B 12.74 / C 22.61)
All choices made on our own validation, never on the leaderboard.
- [x] **Task B:** two-model Huber ensemble (MW + MW÷7-day-mean), trip-outage hours dropped from the target. Day-ahead backtest **0.491 → 0.474 MW**; 45-day holdout R² 0.937.
- [x] **Task C:** margin re-selected with the new forecaster → still soft caps + 7.5%; June holdout cost **81,105**.
- [x] **Task A:** tested temperature/load-trend features, bigger models, and target-day shedding. None beat Hamza's model on forward CV → unchanged.
- [x] **Task C look-ahead (~15:35):** whole-day beam search replaces hour-by-hour greedy as default. June holdout cost **81,105 → 78,251**; also better on selection days. `python -m task_c_mvp.validate_beam`.
- [x] **Overfitting checks:** Task B better in all 4 separate periods (−4% to −7%, best in summer/autumn like the test). Task A stable AUC 0.74–0.79 across all periods. No choice was made from the leaderboard.

## Hamza — final comparison against 07d5b36
- [x] Added feeder/hour identity. Same-window demand RMSE improved from 0.4737 to 0.4681 MW.
- [x] Kept beam as default. June cost improved from 78,251 to 76,273; April cost rose from 69,157 to 69,205. Risk planner remains experimental.
- [x] Verified 20 tests, frontend build, template IDs and byte-identical Task A. See stats.md for the comparisons.
