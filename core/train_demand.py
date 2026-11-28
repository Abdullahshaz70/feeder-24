"""core/train_demand.py  --  train the Task B demand model and save it.

    python core/train_demand.py --data data/train

Builds clean-demand training frame, does a time-based validation split, reports
RMSE / R2, then refits on all data and saves core/models/demand.pkl.
"""
from __future__ import annotations
import argparse
import os
import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score

from core.load import load_folder
from core.features import build_features, FEATURES

CAT = ["category", "loss_band", "grid_station"]


def _xy(feats: pd.DataFrame):
    df = feats.dropna(subset=["load_mw"]).copy()
    X = df[FEATURES].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    y = df["load_mw"].astype(float)
    return X, y, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "models", "demand.pkl"))
    args = ap.parse_args()

    t0 = time.time()
    print(f"[demand] loading {args.data} ...")
    data = load_folder(args.data)
    print("[demand] building features ...")
    feats = build_features(data)
    X, y, df = _xy(feats)
    print(f"[demand] training rows: {len(X):,}  features: {len(FEATURES)}")

    # time-based split: last 45 days as validation
    cutoff = df["ts_local"].max() - pd.Timedelta(days=45)
    tr = df["ts_local"] < cutoff
    va = ~tr
    params = dict(objective="regression", n_estimators=600, learning_rate=0.05,
                  num_leaves=64, subsample=0.8, colsample_bytree=0.8,
                  min_child_samples=40, random_state=42, n_jobs=-1)

    m = lgb.LGBMRegressor(**params)
    m.fit(X[tr.values], y[tr.values], categorical_feature=CAT,
          eval_set=[(X[va.values], y[va.values])],
          callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)])
    pred = np.clip(m.predict(X[va.values]), 0, None)
    rmse = mean_squared_error(y[va.values], pred) ** 0.5
    r2 = r2_score(y[va.values], pred)
    print(f"[demand] VALIDATION  RMSE={rmse:.4f} MW   R2={r2:.4f}   (n_val={int(va.sum()):,})")

    # baseline comparison: predict hod_mean
    base = np.clip(df.loc[va.values, "hod_mean"].fillna(df["feeder_mean"]).values, 0, None)
    base_rmse = mean_squared_error(y[va.values], base) ** 0.5
    print(f"[demand] baseline (hour-of-day mean) RMSE={base_rmse:.4f} MW")

    # refit on ALL data with the chosen n_estimators
    best_n = m.best_iteration_ or params["n_estimators"]
    final = lgb.LGBMRegressor(**{**params, "n_estimators": best_n})
    final.fit(X, y, categorical_feature=CAT)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES,
                 "val_rmse": rmse, "val_r2": r2}, args.out)
    size_kb = os.path.getsize(args.out) / 1024
    print(f"[demand] saved {args.out}  ({size_kb:.0f} KB)  in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
