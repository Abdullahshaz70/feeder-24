"""task_c_mvp/validate_softcaps.py (run: python -m task_c_mvp.validate_softcaps).
Hard vs soft caps x safety margin, using Shafique's validation method
(task_c_mvp/validate.py): pre-June forecaster, real June demand, select on early
June, report late June. Supply scenarios: his 0.90/1.00/1.10 plus a tighter 0.80
(declared before running, because real test supply has p10 = 0.74 of demand)."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import os; os.chdir(__import__("pathlib").Path(__file__).resolve().parents[1])
from collections import defaultdict
import numpy as np, pandas as pd, lightgbm as lgb
from core.features import FEATURES, build_features
from core.load import load_folder
from task_c_mvp.plan import plan_station
from task_c_mvp.replay import replay_station
from task_c_mvp.validate import clean_reference, forecast_day, CUTOFF, MARGINS

FACTORS = (.80, .90, 1.0, 1.10)


def scenarios(data, reference, day, model):
    meta = data["feeders"].set_index("feeder_id")
    forecast = forecast_day(data, day, model, meta.index)
    history = reference.loc[day - pd.Timedelta(days=7):day - pd.Timedelta(hours=1)]
    profile = history.groupby(history.index.hour).median().fillna(history.median())
    actual = reference.reindex(pd.date_range(day, periods=24, freq="h"))
    actual.index = actual.index.hour
    actual = actual.fillna(profile)
    for _, group in meta.groupby("grid_station"):
        ids = group.index
        base = profile[ids].sum(axis=1).to_numpy()
        evening = np.arange(24) >= 17
        for factor in FACTORS:
            supply = base * factor * np.where(evening, .85, 1.0)
            yield (forecast[ids].to_numpy(), actual[ids].to_numpy(), supply,
                   group.priority_weight.to_numpy(), group.critical.to_numpy(bool))


data = load_folder("data/train")
ref = clean_reference(data)
training = dict(data)
training["meter"] = data["meter"].loc[data["meter"].ts_local < CUTOFF]
from core.demand import fit_models, predict_bundle, training_frame


class Forecaster:  # same model family as the shipped Task B model, fitted before June only
    def __init__(self, bundle):
        self.bundle = bundle

    def predict(self, X):
        return predict_bundle(self.bundle, X)


model = Forecaster(fit_models(training_frame(build_features(training), data["trips"])))
configs = [("nothing", None)] + [(mode, m) for mode in ("hard", "soft") for m in MARGINS]
results = {}
for label, days in [("selection", range(1, 16, 2)), ("holdout", range(17, 31, 2))]:
    cost, over = defaultdict(float), defaultdict(int)
    for d in days:
        for pred, act, sup, w, crit in scenarios(data, ref, pd.Timestamp(2026, 6, d), model):
            for mode, m in configs:
                cmd = (np.zeros_like(act, bool) if mode == "nothing"
                       else plan_station(pred, sup, w, crit, m, soft_caps=(mode == "soft")))
                r = replay_station(act, sup, w, crit, cmd)
                cost[(mode, m)] += r.cost; over[(mode, m)] += r.overload_hours
    results[label] = (cost, over)
sel, hold = results["selection"], results["holdout"]
best = min([c for c in configs if c[0] != "nothing"], key=sel[0].get)
best_hard = min([c for c in configs if c[0] == "hard"], key=sel[0].get)
print(f"{'config':14s} {'select cost':>12s} {'holdout cost':>13s} {'holdout overload-h':>19s}")
for c in configs:
    print(f"{c[0]+' '+str(c[1]):14s} {sel[0][c]:12,.0f} {hold[0][c]:13,.0f} {hold[1][c]:19d}")
print(f"\nchosen on selection days: {best}   (best hard-cap: {best_hard})")
print(f"holdout: chosen {hold[0][best]:,.0f} vs current planner (hard, 0.0) {hold[0][('hard', 0)]:,.0f} "
      f"-> {1 - hold[0][best] / hold[0][('hard', 0)]:.1%} lower; vs shed-nothing {1 - hold[0][best] / hold[0][('nothing', None)]:.1%} lower")
