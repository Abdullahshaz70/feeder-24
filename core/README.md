# Lane: Data Core + Task B (Demand) — **Abdullah Shahzad**

> Feed this file **and** `../CONTRACT.md` to your AI. Together they are self-contained.
> You are the critical path: the other two lanes depend on your loader + feature table.

---

## 0. The problem (shared context)

A power utility runs **40 feeders** (11 kV lines) from **5 grid stations** (`GS1`–`GS5`).
Each evening the control room must plan the next day: (A) which feeders will trip,
(B) how much power each will draw hourly, (C) which to switch off when supply is short.
We build the tool from **18 months of messy real data** (1 Mar 2025 – 30 Jun 2026).
There are **15 test windows**; each gives 7 days of history + one target day to predict.

**You own two things:** the shared data pipeline (everyone uses it) and **Task B**.

---

## 1. Data dictionary (files in a data folder)

| File | Columns |
|---|---|
| `feeders.csv` | `feeder_id, grid_station, category, critical, capacity_mw, transformer_age_years, loss_band, priority_weight, commissioned` |
| `calendar.csv` | `date, is_holiday, ramadan` |
| `meter_readings.csv` | `feeder_id, ts (UTC!), load (MW actually flowed), voltage_kv` |
| `shedding_log.csv` | `feeder_id, date (dd/mm/yyyy), start_time (HH:MM), end_time, type` |
| `trip_log.csv` | `feeder_id, trip_time, restored_time, cause` |
| `weather.csv` | `ts_local (PKT), temp_c, humidity, wind_kmh, rain_mm, cloud_pct, source` |
| `station_supply.csv` (test) | `window_id, grid_station, date, hour, available_mw` |
| `task_b_rows.csv` (test) | `row_id, window_id, feeder_id, date, hour` |

40 feeders `F01`–`F40`. **Critical: F04, F05, F08, F16, F22.**

---

## 2. Your deliverable #1 — the shared pipeline (`core/load.py`, `core/features.py`)

Everyone calls these, so ship a **rough version in the first 45 min** so Hamza & Shafique
are unblocked, then refine.

```python
def load_folder(path) -> dict   # keys: feeders, calendar, meter, shedding, trips,
                                #       weather, station_supply, task_a_rows, task_b_rows
def build_features(data) -> pd.DataFrame   # 1 row per (feeder_id, ts_local hour)
```

**Cleaning you must do (this is where points are won):**
- **Timezone:** `meter.ts` is **UTC** → add 5h to get PKT (`ts_local`). Weather/logs/blocks
  are already PKT. If you skip this, every lane's features are 5 hours misaligned.
- **Duplicate / swapped meters:** same `(feeder_id, ts)` appearing twice; sudden step-
  changes in level when a meter is replaced. De-dup; consider per-feeder normalization or
  a "recent level" baseline so lags are robust to swaps.
- **Dropped links / gaps:** missing hours → reindex to a full hourly grid, mark as missing,
  interpolate carefully (don't fabricate across big gaps).
- Join weather (nearest hour), calendar (by date), feeder metadata (by feeder_id).

**Feature ideas for `build_features`:** hour-of-day, day-of-week, is_holiday, ramadan,
temp/humidity/rain/cloud, lag loads (1h, 24h, 168h), rolling mean/max (24h), feeder
category/loss_band/capacity/age, per-feeder mean load.

---

## 3. Your deliverable #2 — Task B demand forecast (`core/demand.py`, `core/train_demand.py`)

**Goal:** for each row in `task_b_rows.csv` (feeder × target day × hour) output `demand_mw`
= the load the feeder **would draw if it stayed ON the whole hour**.

```python
def predict_demand(data, feats) -> pd.DataFrame   # [row_id, demand_mw]
```

### ⚠️ The key insight that wins Task B
The meter only records **what actually flowed**, not demand. Two distortions in the
training target you must remove before fitting:
1. **Shed hours:** when a feeder was switched off (see `shedding_log`), `load` is ~0 or
   depressed. Training on those as "demand" teaches your model to under-predict. → Drop or
   mask hours overlapping a shedding entry.
2. **Pick-up spikes:** after an outage of `k` hours, the first hour back draws
   `demand × (1 + 0.12 × k)` (k capped at 3). These spikes are in the history. → Detect
   first-hour-after-shed and down-scale, or drop, so you learn the *clean baseline*.
   (The replay in Task C re-adds pickup itself, so predict clean demand.)

So: build target from meter `load`, **exclude/clean shed + pickup hours**, then fit a
gradient-boosted regressor (LightGBM) on `feats`. Scored **RMSE** (R² reported).

### Validation
Time-based split (don't shuffle): train on earlier months, validate on the latest, and/or
mimic the test setup (7 days history → next day). Report RMSE in `MODEL_CARD.md`.

---

## 4. Decisions you make
- Feature set + how aggressively to clean meter swaps (don't over-smooth real peaks).
- One global model vs per-category models (start global).
- How to handle feeders with little/odd history (fallback to per-feeder recent mean).
- Whether to commit `.pkl` models (coordinate with team; MVP needs them present).

## 5. Done when
- `load_folder` + `build_features` return clean tables for any `test/`-layout folder.
- `python core/train_demand.py` saves `core/models/demand.pkl`.
- `predict_demand` returns 14,400-row `submission_b.csv` with sane RMSE on your CV.
- Your `MODEL_CARD.md` section is filled.

## 6. Git
Branch `lane/shahzad-core-demand`. You also own the shared files (`CONTRACT.md`,
`requirements.txt`, root `README.md`). Work in `core/`; `git pull origin main` often.
