"""core/backtest_demand.py -- honest day-ahead backtest for Task B (run: python -m core.backtest_demand).
Mimics the test exactly (7 days of history, predict all 24 hours of the next day), on days the model
never saw in training. Uses whatever core/features.py currently contains."""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, lightgbm as lgb
from core.load import load_folder
from core.features import build_features, FEATURES, _mask_shed_pickup

CAT = ["category", "loss_band", "grid_station"]
t0 = time.time()
data = load_folder("data/train")
truth = _mask_shed_pickup(data["meter"], data["shedding"])          # clean demand target
truth = truth.dropna(subset=["load_mw"]).set_index(["feeder_id", "ts_local"])["load_mw"]

feats = build_features(data)
cutoff = feats.ts_local.max().normalize() - pd.Timedelta(days=45)
tr = feats[(feats.ts_local < cutoff)].dropna(subset=["load_mw"])
X = tr[FEATURES].copy()
for c in CAT: X[c] = X[c].astype("category")
model = lgb.LGBMRegressor(objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=64,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=40,
                          random_state=42, n_jobs=-1, verbosity=-1).fit(X, tr.load_mw, categorical_feature=CAT)

# "in-sample style" score (what train_demand.py reports): features see same-day hours
va = feats[feats.ts_local >= cutoff].dropna(subset=["load_mw"])
Xv = va[FEATURES].copy()
for c in CAT: Xv[c] = Xv[c].astype("category")
hour_ahead = float(np.sqrt(np.mean((model.predict(Xv).clip(0) - va.load_mw) ** 2)))

# honest day-ahead: rebuild each validation day as a test-style window
ids = data["feeders"].feeder_id.tolist()
errs = []
days = pd.date_range(cutoff + pd.Timedelta(days=7), feats.ts_local.max().normalize() - pd.Timedelta(days=1), freq="2D")
for day in days:
    w = dict(data)
    m = data["meter"]
    w["meter"] = m[(m.ts_local >= day - pd.Timedelta(days=7)) & (m.ts_local < day)]
    w["task_b_rows"] = pd.DataFrame([(i, -1, f, str(day.date()), h) for i, (f, h) in
                                     enumerate((f, h) for f in ids for h in range(24))],
                                    columns=["row_id", "window_id", "feeder_id", "date", "hour"])
    f = build_features(w)
    Xd = f[FEATURES].copy()
    for c in CAT: Xd[c] = Xd[c].astype("category")
    f["pred"] = model.predict(Xd).clip(0)
    key = pd.MultiIndex.from_arrays([f.feeder_id, f.ts_local])
    f["actual"] = truth.reindex(key).to_numpy()
    f = f.dropna(subset=["actual"])
    errs.append((f.pred - f.actual).to_numpy())
e = np.concatenate(errs)
print("Task B day-ahead backtest")
print(f"  hour-ahead style RMSE (what we reported): {hour_ahead:.4f}")
print(f"  HONEST day-ahead RMSE on {len(days)} held-out days, {len(e):,} feeder-hours: {np.sqrt(np.mean(e**2)):.4f}")
print(f"  ({time.time()-t0:.0f}s)")
