# Lane: Task C — Shedding plan + the MVP app — **Abdullah Shafique**

> Feed this file **and** `../CONTRACT.md` to your AI. Together they are self-contained.
> Task C is an **optimizer, not an ML model**. You can build + test it on a *dummy*
> forecast, and only plug in Shahzad's real Task B output at the very end.

---

## 0. The problem (shared context)

A power utility runs **40 feeders** (11 kV lines) from **5 grid stations** (`GS1`–`GS5`).
Each evening the control room plans the next day: (A) trips, (B) hourly demand,
(C) which feeders to switch off when supply is short. There are **15 test windows**;
each gives 7 days history + one target day. **You own Task C and the MVP app.**

---

## 1. Task C — what you produce

For every row in `test/task_b_rows.csv` (feeder × target day × hour) output `shed`:
`1` = feeder switched off that hour, `0` = stays on.

```python
# task_c_mvp/plan.py
def make_plan(sub_b, station_supply, feeders) -> pd.DataFrame   # [row_id, shed]
```
`sub_b` = Task B forecast `[row_id, demand_mw]` (use a dummy while Shahzad's isn't ready).
`station_supply` = `[window_id, grid_station, date, hour, available_mw]`.
**Output `submission_c.csv`:** `row_id, shed` (14,400 rows).

---

## 2. The replay rules (your cost function — optimize against these)

Your plan is replayed against **real** demand. Lower total cost wins.

1. **Unserved load:** each hour a feeder is off → cost = `real_demand_mw × priority_weight`.
2. **Overload (catastrophic):** if feeders left ON at a station draw more than
   `available_mw` that hour, the **station breaker opens** — *every* feeder on it (critical
   included) loses that hour and is charged per rule 1. **Avoid this at all costs.**
3. **Pick-up:** a feeder shed for `k` consecutive hours draws `demand × (1 + 0.12k)`
   (k capped at 3) in its **first hour back**. This counts toward the overload check.
   Only hours *you* shed count toward k; an hour lost to overload does not.
4. **Critical feeders (F04, F05, F08, F16, F22): never shed.** If you do, instruction is
   ignored and you're charged **30/hour**.
5. **Daily limit:** no feeder off > **6 hours/day** → each extra hour charged **15**.
6. **No long outages:** no feeder off > **2 hours in a row** → each extra hour charged **15**.

Rules 5 & 6 are *charges, not bans*. Shedding nothing is valid but the most expensive plan.

---

## 3. Recommended heuristic (greedy, per station per hour)

For each `(grid_station, hour)`:
1. Compute predicted draw of all ON feeders (including pick-up for feeders returning this hour).
2. If total ≤ `available_mw × (1 - safety_margin)` → shed nobody.
3. Else shed feeders one by one, cheapest first, until under budget. **Shed priority =
   lowest `priority_weight × predicted_demand`** (least important load lost first).
4. **Never** select a critical feeder. Respect the 2-in-a-row cap (rule 6) — rotate which
   feeders you shed across hours instead of keeping one off. Track per-feeder shed hours so
   you stay ≤6/day (rule 5) and account for pick-up when a feeder comes back.

**`safety_margin`** is your key tunable: a small buffer (e.g. 3–8%) below `available_mw` so a
Task-B forecast error doesn't trip the breaker (rule 2 is far more expensive than shedding a
little extra). Pick it on historical replay, write it in `MODEL_CARD.md`.

Build a small **replay simulator** (same rules) to score candidate plans on training days —
that's how you tune the margin without touching the scoreboard.

---

## 4. The MVP app (judged live — big share of the marks)

A judge will watch this run. It must:
- Take a **folder in the `data/test` layout** (new window, same columns).
- **Run the trained models** (no retraining, no code edits, no copy-pasting numbers) via
  the shared entry point.
- **Show** the demand forecast, trip risk and shedding plan for a chosen **grid station +
  day**, readable by an engineer (tables + a chart or two).
- Let the user **download `submission_a.csv`, `submission_b.csv`, `submission_c.csv`**.

Suggested: **Streamlit** (`task_c_mvp/app.py`) — fastest path to a clean UI. Also build the
shared entry point `run.py` (repo root):
```
python run.py --input <folder> --out outputs/   # writes the 3 submission CSVs
```
`run.py` imports `core.load.load_folder`, `core.features.build_features`,
`task_a.model.predict_trip`, `core.demand.predict_demand`, `task_c_mvp.plan.make_plan`
(all defined in `../CONTRACT.md`). Use **stubs** for the ones not ready yet so the app runs
end-to-end from hour 1.

---

## 5. Decisions you make
- `safety_margin` value (tune on the replay simulator).
- Shed-priority tie-breaks; how to rotate feeders to respect the 2h-in-a-row rule.
- MVP framework (Streamlit recommended) and what charts to show.

## 6. Done when
- `make_plan` returns a valid 14,400-row `submission_c.csv` that beats "shed nothing" on
  your replay simulator.
- `run.py` produces all 3 CSVs on `data/test`; the Streamlit app shows a station/day and
  downloads the files.
- Your `MODEL_CARD.md` section (heuristic + safety margin) is filled.

## 7. Git
Branch `lane/shafique-task-c-mvp`. Work in `task_c_mvp/` and own `run.py`. `git pull origin
main` to pick up real `core/` + `task_a/` as they land; until then, stubs.

## Verified planner and CLI handoff

From the repository root, run the following with the project dependencies installed.

```powershell
python run.py --input data/test --out outputs/
python -m unittest task_c_mvp.test_plan task_c_mvp.test_stress task_c_mvp.test_pipeline
python -m task_c_mvp.validate
```

The UI can import `generate_submissions(folder)` from `run.py` to receive the A, B and C DataFrames in template order. For standalone planning with a two-column demand forecast, call `make_plan(sub_b, station_supply, feeders, task_b_rows=rows)`. The mapping supplies each forecast's feeder and hour. A forecast already joined to those keys works with three positional arguments.

The validation command fits a temporary historical demand model, selects the safety margin on early June dates, and evaluates it on later dates. Each date uses a seven-day input window and observed weather. Synthetic supply is 90%, 100% or 110% of the prior-week typical load, scaled by a further 0.85 from 17:00. The replay counts all actual outage hours toward duration penalties and only scheduled hours toward restoration pick-up. Results are in MODEL_CARD.md.

The integration tests use the local dataset and both packaged models. They compare each shuffled and renumbered test window with its full-batch result, then exercise the planner on 300 repeated windows. Export writers share an OS lock. If a CSV is open in a program that blocks replacement, the CLI restores the previous files and reports the error. Close the file and retry.
