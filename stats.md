# FEEDER-24 — Run comparison: previous submission vs current run

## Third submission candidate — Task A forecast-load feature (28 Nov ~17:10)

Public board after submission 2: A 11.28 · B 13.23 · C 22.74 = 47.25 (rank 13). Task A was
the clear gap (teams above us: 11.8–13.0), so this round changes Task A only.
**B and C files are byte-identical to submission 2.**

| Task A (Hamza's protocol, nothing from the leaderboard) | Submission 2 | Candidate |
|---|---|---|
| Forward CV ROC-AUC / F1 (Jul 2025–May 2026) | 0.7580 / 0.2580 | **0.7613 / 0.2640** |
| CV AUC per fold | .751 / .739 / .743 / .778 | **.759 / .742 / .743 / .781** |
| June holdout ROC-AUC / F1 (cut-off locked from CV) | 0.7864 / 0.3624 | **0.8010 / 0.3756** |
| Test flags | 323 (13.5%) | 344 (14.3%) |

New input: the Task B day-ahead forecast for the target block ÷ feeder capacity (out-of-fold
in training). Also tested and **not** shipped: 3-seed Task B averaging (−0.0% / −0.5% / −0.3%
RMSE, not worth 3× model size); cause-specific trip history (overload trips occur at the same
load as other causes, so causes carry no extra signal).

## Latest candidate — Hamza's independent verification against `07d5b36`

Task B adds two categorical inputs to Shahzad's Huber ensemble: feeder identity and feeder × hour. Both use information available before the forecast. Task A retains its locked classifier and threshold. Task C ships the existing beam planner with the new demand predictions.

| Chronological evaluation (lower is better) | Partner | New default |
|---|---:|---:|
| B · same 19 test-style days, 13,758 clean feeder-hours, RMSE in MW | 0.4737 | **0.4681** |
| B · July–August 2025, all 44,489 eligible hours | 0.4551 | **0.4411** |
| B · September–October 2025, all 46,481 eligible hours | 0.3165 | **0.3098** |
| B · April 2026, all 24,550 eligible hours | 0.38175 | 0.38170 |
| C · late April replay cost (overloaded station-hours) | **69,157** (60) | 69,205 (58) |
| C · late June replay cost (overloaded station-hours) | 78,251 (170) | **76,273** (170) |

Each B comparison fits both models before the start of its evaluation period. The all-hour checks use the chronological feature table; the 19-day check rebuilds each input window independently. April was effectively flat. Test labels are hidden.

**Experimental C policy.** `python -m task_c_mvp.validate_risk` compares both forecasts and planners on the same seven evaluation days and four synthetic supply scenarios per month. The risk planner uses correlated feeder forecast errors from the preceding month, obtained from a model trained before that month. It cost **71,947** in June (82 overloads) but **73,063** in April (26 overloads). The April cost increase disqualified it as a default. Use `planner="risk"` for experiments with the packaged June calibration. Historical demand during missing hours is approximated from prior-week profiles.

The remaining sections document the earlier comparison and its historical leaderboard estimates.

For Hamza to re-test before we resubmit. Every number below comes from code in this
repo. **Nothing was chosen by looking at the leaderboard.**

| | Previous run (submitted) | Current run (to submit) |
|---|---|---|
| Commit | `4e46836` (28 Nov 14:58) | `b0bf7fe` (28 Nov 15:36) on `main` |
| Leaderboard (5 public windows) | **A 11.28 · B 12.74 · C 22.61 = 46.63** | not submitted yet |
| Expected (rough, see §7) | — | **A 11.28 · B ~13.2–13.6 · C ~23.3–24.1 ≈ 47.5–49** |
| Model size | 3.35 MB | **2.38 MB** |
| Full run, 15 windows, incl. Python startup | 8.9 s | 13.6 s |

---

## 1. What changed

| Task | Previous run | Current run |
|---|---|---|
| **A** trip risk | 7-leaf LightGBM, locked cut-off 0.131 (Hamza) | **unchanged** (predictions identical) |
| **B** demand | one LightGBM, L2 loss, trained on all metered hours | **average of two LightGBM models with Huber loss** (one predicts MW, one predicts MW ÷ the feeder's 7-day mean); trip-outage hours removed from the training target |
| **C** shedding | hour-by-hour greedy planner, soft caps, 7.5% margin | **whole-day beam search** (keeps the 16 cheapest partial day-plans each hour), soft caps, 7.5% margin |

Same in both runs: day-ahead features (only data up to the previous midnight, ≤7 days),
rules 5/6 treated as 15/hour charges, critical feeders never shed.

---

## 2. Validation metrics (offline, never the leaderboard)

### Task A — unchanged
| Metric | Previous | Current |
|---|---|---|
| Forward CV (Jul 2025–May 2026) ROC-AUC / F1 | 0.7580 / 0.2580 | same |
| June 2026 holdout ROC-AUC / F1 | 0.7864 / 0.3624 | same |

Experiments that **did not** beat this on forward CV, so they were not shipped:
temperature-change and load-trend features (CV AUC 0.7582, noise), bigger models
(0.7540–0.7554), target-day shedding (not given in the test; also no effect on trip rate in training).

### Task B — day-ahead RMSE (MW), truth = clean demand
Test-style windows (7 days of history → predict all 24 hours of the next day), model
trained only on data before each period.

| Period | Previous model | Current model | Change |
|---|---|---|---|
| Jul–Aug 2025 (summer, like the test) | 0.4706 | **0.4426** | **−6.0%** |
| Sep–Oct 2025 (autumn, like the test) | 0.3469 | **0.3232** | **−6.8%** |
| Dec 2025–Jan 2026 (winter) | 0.2659 | **0.2547** | −4.2% |
| May–Jun 2026 (latest; `python -m core.backtest_demand`) | 0.4911 | **0.4737** | −3.5% |

Better in **every** period → not overfitting one stretch of time.
45-day holdout (current model): RMSE 0.472 MW, R² 0.937.

### Task C — replay cost on real June demand (lower is better)
Forecaster trained before June; supply scenarios 80/90/100/110% of prior-week typical
load (×0.85 from 17:00); settings chosen on June 1–15, reported on June 17–29.

| Planner | Selection days (Jun 1–15) | Holdout days (Jun 17–29) | Holdout overload-hours |
|---|---|---|---|
| Shed nothing | 770,783 | 547,016 | 2,109 |
| Previous run (greedy, previous forecaster) | 114,540 | 83,800 | 191 |
| Greedy + current forecaster | 115,257 | 81,105 | 154 |
| **Current run (beam + current forecaster)** | **110,657** | **78,251** | 170 |

Previous → current: **−6.6%** holdout cost. Margin stability (beam, holdout):
5% → 81,848 · **7.5% → 78,251** · 10% → 74,912. Neighbouring margins are close, so
7.5% (picked on the selection days) is not a knife-edge.
Reproduce: `python -m task_c_mvp.validate_beam`.

---

## 3. The test predictions themselves (15 windows)

### Task A (2,400 rows): identical in both runs
Mean `trip_prob` 0.0634 · 323 flags (13.5%) · mean prob by block:
0 → 0.043, 1 → 0.048, 2 → 0.087, 3 → 0.077 (afternoon/evening riskiest, as in training).

### Task B (14,400 rows)
| | Previous | Current |
|---|---|---|
| Mean / median MW | 3.121 / 2.805 | 3.159 / 2.835 |
| Std / min / max MW | 1.767 / 0.177 / 9.468 | 1.804 / 0.199 / 9.017 |

Current − previous: mean +0.038 MW, mean absolute change 0.093 MW, correlation 0.9967,
229 rows changed by more than 0.5 MW. The current model is slightly higher on
average, consistent with removing outage hours (which were too low) from training.

Mean MW by station (previous → current): GS1 2.790 → 2.826 · GS2 3.010 → 3.042 ·
GS3 3.588 → 3.604 · GS4 3.109 → 3.165 · GS5 3.119 → 3.173.

### Task C (14,400 rows)
| | Previous | Current |
|---|---|---|
| Shed feeder-hours | 2,422 | 2,446 |
| Critical feeders shed | 0 | 0 |
| Feeder-days off > 6 h (rule 5 charge) | 92 | **83** |
| Feeder-days with 3+ hours in a row (rule 6 charge) | 16 | **7** |
| Rows that changed | — | 2,560 |

Shed hours by station (previous → current): GS1 471 → 487 · GS2 554 → 550 ·
GS3 512 → 494 · GS4 450 → 474 · GS5 435 → 441.

**Replay of both plans on the test days, using a forecast as stand-in demand** (the
real test demand is hidden, so this only checks the plans are sane, not the score):

| Stand-in demand | Shed nothing | Previous plan | Current plan |
|---|---|---|---|
| Previous forecast | 261,864 (1,065 overload-h) | 16,304 (0) | **15,990 (0)** |
| Current forecast | 278,792 (1,103 overload-h) | 17,118 (3) | **16,183 (0)** |

The current plan is cheaper under **both** forecasts, including the previous one it was
not built from.

---

## 4. Tests run on the current commit
- Task A unit tests: 3/3 pass (`python -m unittest task_a.test_features`)
- Task C tests: 16/16 pass (`python -m unittest task_c_mvp.test_plan task_c_mvp.test_stress task_c_mvp.test_pipeline`)
- Backend: `backend/verify.py` passes (API outputs and CSV downloads identical to `run.py`)
- Frontend: production build passes (`npm run build` in `frontend/`)
- All three CSVs match the organizer templates (columns, row IDs, order, value ranges)
- The CSVs in `submission/` regenerate byte-for-byte from `main`

---

## 5. Hamza — test checklist (≈10 minutes)

```powershell
git checkout main
git pull
# data/ must contain the unzipped hackathon data

# 1) unit + integration tests (≈3 min)
python -m unittest task_a.test_features
python -m unittest task_c_mvp.test_plan task_c_mvp.test_stress task_c_mvp.test_pipeline
cd backend; python verify.py; cd ..

# 2) generate the submission and check it against the templates
python run.py --input data/test --out outputs/
python -c "import pandas as pd; [print(k, (pd.read_csv(f'outputs/submission_{k}.csv').row_id.equals(pd.read_csv(f'data/test/sample_submission_{k}.csv').row_id))) for k in 'abc']"

# 3) your Task A must be unchanged
python -m task_a.model --input data/test --out outputs/check_a.csv
python -c "import pandas as pd; print('A unchanged:', pd.read_csv('outputs/check_a.csv').equals(pd.read_csv('outputs/submission_a.csv')))"

# 4) optional: re-run the validations behind sections 2B and 2C (≈2 + ≈4 min)
python -m core.backtest_demand
python -m task_c_mvp.validate_beam
```

Tick when done:
- [x] All 20 unit and pipeline tests pass. Frontend production build passed.
- [x] `outputs/submission_a/b/c.csv` row IDs match the templates (prints `True` three times)
- [x] Task A unchanged (prints `True`)
- [x] Independently reproduced partner backtest RMSE 0.4737 and June beam cost 78,251 on the matching replay.

To regenerate the **previous** run for comparison:
`git worktree add ../prev 4e46836` then, inside it,
`python run.py --input <path-to>/data/test --out <somewhere>`.

---

## 6. What to submit after Hamza's check
- **Form 1** (https://tally.so/r/bZdNOZ): `submission_a.csv`, `submission_b.csv`,
  `submission_c.csv` from `run.py` on `main`.
- **Form 2** (https://tally.so/r/M1R85A), once: code zip (`git archive --format=zip -o FEEDER24_code.zip main`,
  ~2.8 MB), `MODEL_CARD.md`, link `https://github.com/Abdullahshaz70/feeder-24`,
  size/time **"2.38 MB; 13.6 seconds"**.

---

## 7. How the expected score was estimated (rough)
The leaderboard formulas are not published, so this assumes each task's points move
roughly in proportion to its own metric:
- **A:** identical predictions → **11.28**.
- **B:** RMSE −6 to −7% in test-like months → +4–7% → **~13.2–13.6**.
- **C:** replay cost −6.6% on the holdout → +3–7% → **~23.3–24.1**.
- **Total ≈ 47.5–49** (+2–5%). The public board uses only 5 windows, so a real gain
  may show as smaller, or even dip slightly there, while helping on the 10 hidden ones.
