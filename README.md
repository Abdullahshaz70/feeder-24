# FEEDER-24 — Technoverse 5.0 ML Hackathon

Predict tomorrow's feeder **demand** and **trip risk** for a power utility, then decide
the cheapest **load-shedding plan** when power runs short — and wrap it in an **MVP app**
the control room can run on a new data folder.

Build window: **12:00–18:00, 28 Nov 2026.** Up to **6 submissions** (last one counts;
ties broken by *fewer* submissions). Scoreboard uses only 5 of 15 windows — **trust CV, not the board.**

---

## Team & lanes (work in parallel, one folder each)

| Person | Lane | Folder | Branch |
|---|---|---|---|
| **Abdullah Shahzad** | Data core + Task B (Demand) | `core/` | `lane/shahzad-core-demand` |
| **Hamza Zeeshan** | Task A (Trip risk) | `task_a/` | `lane/hamza-task-a` |
| **Abdullah Shafique** | Task C (Shedding) + MVP | `task_c_mvp/` | `lane/shafique-task-c-mvp` |

Read **`CONTRACT.md`** first — it defines the shared interface everyone builds against.
Your detailed brief is the `README.md` inside your folder. **Feed your folder README +
`CONTRACT.md` to your AI assistant** — together they contain everything needed.

---

## The three tasks (quick)

- **A — Trip risk (classification):** per feeder × day × 6h-block → probability of an
  unplanned trip. Scored ROC-AUC + F1.
- **B — Demand (regression):** per feeder × day × hour → MW the feeder *would* draw if
  left on all hour. Scored RMSE / R².
- **C — Shedding (decision):** per feeder × day × hour → shed 0/1 so stations aren't
  overloaded, at **lowest replay cost**. Uses Task B's forecast.

---

## Git workflow — no merge-request pain

We avoid conflicts by **folder ownership**: you only touch files in *your* folder
(plus your own section of `MODEL_CARD.md`). Because branches touch disjoint files,
merges to `main` are clean.

**First time:**
```bash
git clone https://github.com/Abdullahshaz70/feeder-24.git
cd feeder-24
# unzip the hackathon data into ./data  (data/ is gitignored)
python -m venv .venv && . .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
git checkout <your-branch-from-the-table-above>
```

**Daily loop (on YOUR branch):**
```bash
git pull origin main            # get the latest contract/core
# ... work only inside your folder ...
git add <your-folder>
git commit -m "task X: what you did"
git push origin <your-branch>
```

**Merging your work into `main`** (anyone can, since no conflicts):
```bash
git checkout main && git pull
git merge <your-branch>
git push origin main
```

If you ever see a conflict, it means two people touched a shared file
(`CONTRACT.md`, `requirements.txt`, root `README.md`). Only **Shahzad** edits those —
everyone else requests changes in the group chat.

---

## Suggested timeline

1. **12:00–12:45** — Shahzad ships a draft `load_folder` + `build_features`; everyone
   agrees `CONTRACT.md`. Others start against **stubs**.
2. **12:45–14:30** — three lanes in parallel. **Get one valid A+B submission in early.**
3. **14:30–16:00** — improve models; plug real demand into Task C.
4. **16:00–17:15** — time-based CV, lock cut-offs/margins, integrate into MVP, test
   `run.py` on `data/test` as if it were new.
5. **17:15–17:45** — final submit + `MODEL_CARD.md` + code zip.

## Rules that bite
- External data not allowed. Don't tune to the scoreboard. No hand-edited predictions —
  every number comes from `run.py`. The MVP must run your saved models with no retraining.
