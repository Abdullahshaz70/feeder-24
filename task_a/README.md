# Lane: Task A — Trip Risk (classification) — **Hamza Zeeshan**

> Feed this file **and** `../CONTRACT.md` to your AI. Together they are self-contained.
> You depend on Shahzad's `core/` feature table — but you can start on **stubs** now.

---

## 0. The problem (shared context)

A power utility runs **40 feeders** (11 kV lines) from **5 grid stations**. Each evening
the control room plans the next day: (A) which feeders will trip, (B) hourly demand,
(C) which to switch off. We build the tool from **18 months of messy real data**.
There are **15 test windows**; each has 7 days of history + one target day to predict.

**You own Task A: predict unplanned trips.**

---

## 1. What you predict

For every row in `test/task_a_rows.csv` — one per **feeder × target day × 6-hour block** —
output the probability that **at least one unplanned trip starts in that block**, plus your
own 0/1 call.

Blocks (local PKT): `0`=00–06, `1`=06–12, `2`=12–18, `3`=18–24.

```python
# task_a/model.py
def predict_trip(data, feats) -> pd.DataFrame   # [row_id, trip_prob, trip_flag]
```

**Output `submission_a.csv`:** `row_id, trip_prob, trip_flag` (2,400 rows).
- `trip_prob` ∈ [0,1] → scored with **ROC-AUC**.
- `trip_flag` ∈ {0,1} → scored with **F1**. You pick the cut-off (see §4).

---

## 2. Data you have

| File | Use |
|---|---|
| `train/task_a_labels.csv` | `feeder_id, date, block, complaints_24h, trip` — **your training labels** |
| `test/task_a_rows.csv` | `row_id, window_id, feeder_id, date, block, complaints_24h` — rows to predict |
| `train/trip_log.csv` | `feeder_id, trip_time, restored_time, cause` — raw trips (build history features) |
| `feeders.csv` | `grid_station, category, critical, capacity_mw, transformer_age_years, loss_band, priority_weight, commissioned` |
| `core/features.py` (Shahzad) | hourly weather/load/calendar features to aggregate to block level |

`complaints_24h` is given for both train and test rows — **use it, it's a strong signal.**

---

## 3. Approach

1. **Labels:** `train/task_a_labels.csv` already has `trip` per feeder×day×block. That's your y.
2. **Features (aggregate to feeder×day×block):**
   - `complaints_24h` (given).
   - From `core` features over the block's hours: mean/max load, load vs capacity ratio,
     voltage dips (low `voltage_kv`), temp/humidity/rain, hour/block, day-of-week, holiday, ramadan.
   - Feeder metadata: `transformer_age_years`, `loss_band`, `category`, `capacity_mw`.
   - **Trip history:** recent trips per feeder (last 7/30 days), trips in same block
     recently, time since last trip — from `trip_log.csv`.
3. **Model:** gradient-boosted classifier (LightGBM `binary`). Output `predict_proba` → `trip_prob`.
4. **Calibrate** probabilities (helps ROC-AUC ranking and a sensible F1 cut-off).

### ⚠️ Watch out
- **Class imbalance:** trips are rare. Use `scale_pos_weight` / class weights; **don't**
  judge by accuracy. Optimize AUC, then pick the F1 cut-off.
- **Timezone:** blocks are PKT; `core` already converts meter UTC→PKT, so join on `ts_local`.
- **No leakage:** only use history *before* the target day. Validate with a **time-based split**.

---

## 4. The decision you must make before any test score
**The `trip_flag` cut-off.** Rules say you choose it **before seeing the leaderboard**.
Method: on your time-based validation set, sweep thresholds and pick the one that maximizes
**F1**. Lock that number, write it in `MODEL_CARD.md`, and use it in `predict_trip`. Do not
re-tune it to the scoreboard (hidden windows will punish it).

---

## 5. Done when
- `python task_a/train.py` saves `task_a/models/trip.pkl`.
- `predict_trip(data, feats)` returns a 2,400-row `submission_a.csv`.
- You report CV ROC-AUC + F1 and your locked cut-off in `MODEL_CARD.md`.

## 6. Git
Branch `lane/hamza-task-a`. Work only in `task_a/`. `git pull origin main` to get Shahzad's
latest `core/`. While `core` is stub-only, mock `feats` so you're never blocked.

## Running the verified implementation

From the repository root, run `python task_a/train.py` once to create `task_a/models/trip.pkl` on a fresh checkout with the organizer's training files. Hamza's working copy already has the fitted model.

Run `python -m task_a.model --input data/test --out outputs/submission_a.csv` to generate Task A alone. The MVP calls `task_a.model.predict_trip(data, feats)` with the same objects used by the demand model. Run `python -m unittest task_a.test_features` for the cutoff and window-isolation regression checks. The model card records the selected features, validation results and locked threshold.

**Packaged model update:** Fresh checkouts now include `task_a/models/trip.pkl`. Skip the training step above for normal inference.
