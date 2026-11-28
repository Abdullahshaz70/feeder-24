# MODEL_CARD — FEEDER-24 (Team)

> Keep this to ~half a page total. Each lane fills its own section as you go.
> Required by the rules: data prep, validation + results, model choices & tuning,
> classification cut-off, shedding safety margin, model size, full run time.

## Data preparation (shared — Shahzad)
- Timezone fix (meter UTC → PKT), meter-swap / duplicate handling, demand reconstruction.
- _TODO: fill in what was actually done._

## Task A — Trip risk (Hamza)
- Model: _TODO_
- Validation (time-based CV) + ROC-AUC / F1: _TODO_
- **Classification cut-off (chosen before any test score): _TODO_**

## Task B — Demand forecast (Shahzad)
- Model: _TODO_
- Validation RMSE / R²: _TODO_

## Task C — Shedding plan (Shafique)
- Heuristic: _TODO_
- **Safety margin below available_mw: _TODO_**

## System
- Total model size: _TODO_
- Full run time (`run.py` on one test folder): _TODO_
