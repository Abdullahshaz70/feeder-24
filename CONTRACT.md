# FEEDER-24 — The Integration Contract (read this before writing any code)

This is the single source of truth that lets three people work in parallel without
breaking each other. **Do not change a function signature or an output column here
without telling the whole team.** Everything in the three lane READMEs assumes this.

---

## Folder ownership (never edit another lane's folder)

```
feeder-24/
├── README.md              # overview + git workflow (shared, edited by Shahzad only)
├── CONTRACT.md            # this file (shared, edited by Shahzad only)
├── MODEL_CARD.md          # each lane appends its own section
├── requirements.txt       # shared (edited by Shahzad only; others request adds)
├── run.py                 # entry point, owned by Shafique (calls all 3 lanes)
├── core/        ── Abdullah Shahzad   (data loader, features, Task B demand model)
├── task_a/      ── Hamza Zeeshan      (Task A trip-risk model)
└── task_c_mvp/  ── Abdullah Shafique  (Task C shedding optimizer + MVP app)
```

Rule: **you only ever create/edit files inside your own folder** (plus your own
section of `MODEL_CARD.md`). That guarantees branches merge with no conflicts.

---

## The shared data layout

A test/new-data folder looks like this (same columns as `data/test/`):

```
<folder>/
  feeders.csv  calendar.csv
  meter_readings.csv  shedding_log.csv  trip_log.csv  weather.csv
  station_supply.csv  task_a_rows.csv  task_b_rows.csv
```

Put the real data locally at `data/` (it is gitignored — everyone unzips
`FEEDER-24_data.zip` into `data/` themselves). So `data/train/...` and `data/test/...`.

---

## The code contract (3 functions + 1 entry point)

Everyone builds against these signatures. Until a real one exists, call the **stub**
(returns the sample-submission defaults) so nobody is blocked.

### 1. Loader + features — `core/` (Shahzad)
```python
from core.load import load_folder
from core.features import build_features

data = load_folder("data/test")          # -> dict of clean DataFrames (keys below)
feats = build_features(data)              # -> tidy hourly table, key=(feeder_id, ts_local)
```
`data` keys: `feeders, calendar, meter, shedding, trips, weather, station_supply,
task_a_rows, task_b_rows`. `load_folder` already fixes the timezone and cleaning
(see core README). `feats` has one row per feeder per local hour with weather,
calendar, lag/rolling load, and feeder metadata merged in.

### 2. Task A — `task_a/model.py` (Hamza)
```python
from task_a.model import predict_trip
sub_a = predict_trip(data, feats)   # -> DataFrame[row_id, trip_prob, trip_flag]
```
One row per row in `data["task_a_rows"]` (feeder × day × block). 2,400 test rows.

### 3. Task B — `core/demand.py` (Shahzad)
```python
from core.demand import predict_demand
sub_b = predict_demand(data, feats)  # -> DataFrame[row_id, demand_mw]
```
One row per row in `data["task_b_rows"]` (feeder × day × hour). 14,400 test rows.

### 4. Task C — `task_c_mvp/plan.py` (Shafique)
```python
from task_c_mvp.plan import make_plan
sub_c = make_plan(sub_b, data["station_supply"], data["feeders"])
# -> DataFrame[row_id, shed]  (same row_ids as task_b_rows)
```

### Entry point — `run.py` (Shafique)
```
python run.py --input data/test --out outputs/
# writes outputs/submission_a.csv, submission_b.csv, submission_c.csv
# LOADS SAVED MODELS — never retrains. (rules forbid hand-editing/retraining at demo)
```

---

## Output file formats (exact)

| File | Columns | Rows from |
|---|---|---|
| `submission_a.csv` | `row_id,trip_prob,trip_flag` | `task_a_rows.csv` (2,400) |
| `submission_b.csv` | `row_id,demand_mw` | `task_b_rows.csv` (14,400) |
| `submission_c.csv` | `row_id,shed` | `task_b_rows.csv` (14,400) |

`trip_prob` ∈ [0,1], `trip_flag` ∈ {0,1}, `demand_mw` ≥ 0, `shed` ∈ {0,1}.

---

## Trained models

Each lane saves its fitted model to `<lane>/models/*.pkl` via a `train.py` script.
`run.py` only **loads** them. Decide together whether to commit the `.pkl` files
(uncomment the line in `.gitignore`) or share them another way — they must be present
for the MVP demo.

---

## Hard facts about the data (memorize these)

- 40 feeders (`F01`–`F40`), 5 grid stations (`GS1`–`GS5`), 15 test windows (0–14).
- **Critical feeders (never shed): F04, F05, F08, F16, F22.**
- Blocks: `0`=00–06, `1`=06–12, `2`=12–18, `3`=18–24 (local PKT).
- **`meter_readings.ts` is UTC. Everything else is PKT = UTC+5.** Convert before joining.
- Data is raw & dirty: meter swaps, duplicate timestamps, hand-typed logs, dropped
  links, rearranged feeders. Clean in `load_folder` so every lane gets clean input.
