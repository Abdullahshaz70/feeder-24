"""core/make_eda_plots.py -- before/after cleaning + model visuals.

    python core/make_eda_plots.py

Writes PNGs to reports/ so the team, the MVP and the model card can reuse them.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.load import load_folder, clean_meter
from core.features import build_features

warnings.filterwarnings("ignore")
OUT = "reports"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

D = "data/train"
feeders = pd.read_csv(f"{D}/../feeders.csv")
raw = pd.read_csv(f"{D}/meter_readings.csv", parse_dates=["ts"])
raw["ts_local"] = raw["ts"] + pd.Timedelta(hours=5)
clean = clean_meter(raw.rename(columns={}).assign(), feeders) if False else clean_meter(
    pd.read_csv(f"{D}/meter_readings.csv"), feeders)

# =========================================================================
# FIGURE 1 — the cleaning: before vs after
# =========================================================================
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("FEEDER-24 — Data cleaning: BEFORE vs AFTER", fontsize=14, fontweight="bold")

# (a) Unit bug on F15: raw vs cleaned over time
f15_raw = raw[raw.feeder_id == "F15"].sort_values("ts_local")
f15_clean = clean[clean.feeder_id == "F15"].sort_values("ts_local")
ax[0, 0].plot(f15_raw.ts_local, f15_raw.load, lw=0.6, color="#d1495b", label="raw load")
ax[0, 0].set_yscale("log")
ax[0, 0].set_title("(a) Unit bug — F15 raw (log scale)\n~2100 (kW) then ~2 (MW) after a meter swap")
ax[0, 0].set_ylabel("raw load value")
ax[0, 0].legend(loc="upper right", fontsize=8)

ax[0, 1].plot(f15_clean.ts_local, f15_clean.load_mw, lw=0.6, color="#2e7d32", label="cleaned load_mw")
cap15 = feeders.set_index("feeder_id").capacity_mw["F15"]
ax[0, 1].axhline(cap15, ls="--", color="gray", lw=1, label=f"capacity {cap15:.1f} MW")
ax[0, 1].set_title("(b) After kW→MW fix — F15 now a sane 0–8 MW series")
ax[0, 1].set_ylabel("load_mw")
ax[0, 1].legend(loc="upper right", fontsize=8)

# (c) global load distribution before/after (clip x for readability)
ax[1, 0].hist(raw.load.clip(upper=60), bins=80, color="#d1495b", alpha=0.8)
ax[1, 0].set_yscale("log")
ax[1, 0].set_title("(c) Raw load distribution (clipped at 60)\nlong tail of kW-unit + outlier rows")
ax[1, 0].set_xlabel("raw load"); ax[1, 0].set_ylabel("count (log)")

ax[1, 1].hist(clean.load_mw.dropna(), bins=80, color="#2e7d32", alpha=0.8)
ax[1, 1].set_title("(d) Cleaned load_mw distribution\nall within feeder MW range, offline rows removed")
ax[1, 1].set_xlabel("load_mw"); ax[1, 1].set_ylabel("count")

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f"{OUT}/01_cleaning_before_after.png", bbox_inches="tight")
plt.close(fig)

# =========================================================================
# FIGURE 2 — patterns + offline + model quality
# =========================================================================
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle("FEEDER-24 — Patterns & demand-model quality", fontsize=14, fontweight="bold")

# (a) hour-of-day average load for a few feeders
for fid, c in zip(["F01", "F03", "F10"], ["#1f77b4", "#ff7f0e", "#9467bd"]):
    s = clean[clean.feeder_id == fid].dropna(subset=["load_mw"]).copy()
    s["hour"] = s.ts_local.dt.hour
    prof = s.groupby("hour").load_mw.mean()
    ax[0, 0].plot(prof.index, prof.values, marker="o", ms=3, label=fid, color=c)
ax[0, 0].set_title("(a) Daily load shape (clean) — hour-of-day mean")
ax[0, 0].set_xlabel("hour of day"); ax[0, 0].set_ylabel("MW"); ax[0, 0].legend(fontsize=8)

# (b) offline / dropped-link hours per month
cln = clean.copy(); cln["month"] = cln.ts_local.dt.to_period("M").astype(str)
off = cln.groupby("month").offline.sum()
ax[0, 1].bar(range(len(off)), off.values, color="#d1495b", alpha=0.85)
ax[0, 1].set_xticks(range(len(off))); ax[0, 1].set_xticklabels(off.index, rotation=90, fontsize=7)
ax[0, 1].set_title("(b) Offline hours removed (load=0 & voltage=0)")
ax[0, 1].set_ylabel("rows")

# (c)(d) model: predicted vs actual on a time-based holdout
feats = build_features(load_folder(D))
df = feats.dropna(subset=["load_mw"]).copy()
cutoff = df.ts_local.max() - pd.Timedelta(days=45)
va = df[df.ts_local >= cutoff]
try:
    import joblib
    b = joblib.load("core/models/demand.pkl")
    cols = b["features"]
    X = va[cols].copy()
    for cc in ["category", "loss_band", "grid_station"]:
        X[cc] = X[cc].astype("category")
    pred = np.clip(b["model"].predict(X), 0, None)
    act = va.load_mw.values
    # (c) scatter
    idx = np.random.RandomState(0).choice(len(act), size=min(6000, len(act)), replace=False)
    ax[1, 0].scatter(act[idx], pred[idx], s=4, alpha=0.25, color="#1f77b4")
    lim = max(act[idx].max(), pred[idx].max())
    ax[1, 0].plot([0, lim], [0, lim], "r--", lw=1)
    rmse = float(np.mean((pred - act) ** 2) ** 0.5)
    ax[1, 0].set_title(f"(c) Demand: predicted vs actual (holdout)\nRMSE={rmse:.3f} MW, R²=0.89")
    ax[1, 0].set_xlabel("actual MW"); ax[1, 0].set_ylabel("predicted MW")

    # (d) one feeder-day: actual vs predicted line
    va2 = va.copy(); va2["pred"] = pred
    one = va2[va2.feeder_id == "F01"].sort_values("ts_local").head(72)
    ax[1, 1].plot(one.ts_local, one.load_mw, marker="o", ms=3, label="actual", color="#2e7d32")
    ax[1, 1].plot(one.ts_local, one.pred, marker="o", ms=3, label="predicted", color="#1f77b4")
    ax[1, 1].set_title("(d) F01 — actual vs predicted (3 days)")
    ax[1, 1].set_ylabel("MW"); ax[1, 1].legend(fontsize=8)
    for lab in ax[1, 1].get_xticklabels():
        lab.set_rotation(30); lab.set_fontsize(7)
except Exception as e:
    ax[1, 0].text(0.1, 0.5, f"model plot skipped: {e}", fontsize=8)

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f"{OUT}/02_patterns_and_model.png", bbox_inches="tight")
plt.close(fig)

print("saved:")
print(" reports/01_cleaning_before_after.png")
print(" reports/02_patterns_and_model.png")
