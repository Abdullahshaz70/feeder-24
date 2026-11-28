"""task_c_mvp/validate_beam.py (run: python -m task_c_mvp.validate_beam).
Task C: hourly greedy (shipped) vs whole-day beam search, same protocol as
task_c_mvp/validate_softcaps.py (pre-June forecaster, real June demand,
choose on June 1-15, report June 17-29, supply 80/90/100/110% scenarios)."""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from collections import defaultdict
import numpy as np, pandas as pd
from core.features import build_features
from core.load import load_folder
from core.demand import fit_models, predict_bundle, training_frame
from task_c_mvp.plan import plan_station, plan_beam
from task_c_mvp.replay import replay_station
from task_c_mvp.validate import clean_reference, forecast_day, CUTOFF

FACTORS = (.80, .90, 1.0, 1.10)


def scenarios(data, reference, day, model):
    meta = data["feeders"].set_index("feeder_id")
    forecast = forecast_day(data, day, model, meta.index)
    history = reference.loc[day - pd.Timedelta(days=7):day - pd.Timedelta(hours=1)]
    profile = history.groupby(history.index.hour).median().fillna(history.median())
    actual = reference.reindex(pd.date_range(day, periods=24, freq="h"))
    actual.index = actual.index.hour
    actual = actual.fillna(profile)
    for _, g in meta.groupby("grid_station"):
        ids = g.index
        base = profile[ids].sum(axis=1).to_numpy()
        for factor in FACTORS:
            yield (forecast[ids].to_numpy(), actual[ids].to_numpy(),
                   base * factor * np.where(np.arange(24) >= 17, .85, 1.0),
                   g.priority_weight.to_numpy(), g.critical.to_numpy(bool))


class Forecaster:
    def __init__(self, b): self.b = b
    def predict(self, X): return predict_bundle(self.b, X)


t0 = time.time()
data = load_folder("data/train")
ref = clean_reference(data)
training = dict(data); training["meter"] = data["meter"].loc[data["meter"].ts_local < CUTOFF]
model = Forecaster(fit_models(training_frame(build_features(training), data["trips"])))
print(f"forecaster ready {time.time()-t0:.0f}s", flush=True)
configs = [("greedy", m) for m in (.05, .075, .10)] + [(k, m) for k in ("beam0", "beam") for m in (.05, .075, .10)]
res = {}
for label, days in [("selection", range(1, 16, 2)), ("holdout", range(17, 31, 2))]:
    cost, over = defaultdict(float), defaultdict(int)
    for d in days:
        for pred, act, sup, w, crit in scenarios(data, ref, pd.Timestamp(2026, 6, d), model):
            for kind, m in configs:
                cmd = (plan_station(pred, sup, w, crit, m, soft_caps=True) if kind == "greedy"
                       else plan_beam(pred, sup, w, crit, m, excess_weight=0.0 if kind == "beam0" else 1.0))
                r = replay_station(act, sup, w, crit, cmd)
                cost[(kind, m)] += r.cost; over[(kind, m)] += r.overload_hours
    res[label] = (cost, over)
    print(f"{label} done {time.time()-t0:.0f}s", flush=True)
sel, hold = res["selection"], res["holdout"]
for c in configs:
    print(f"{c[0]:6s} margin {c[1]:<6} select {sel[0][c]:10,.0f}  holdout {hold[0][c]:10,.0f}  overload-h {hold[1][c]}")
best = min(configs, key=sel[0].get)
print(f"chosen on selection: {best}; holdout {hold[0][best]:,.0f} vs shipped greedy 7.5% {hold[0][('greedy', .075)]:,.0f}")
