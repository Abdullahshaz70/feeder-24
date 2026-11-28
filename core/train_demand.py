"""core/train_demand.py  --  train the Task B demand model and save it.

    python -m core.train_demand --data data/train

Reports a 45-day holdout (features are day-ahead, so this is a day-ahead score),
then refits on all data and saves core/models/demand.pkl.
The headline metric is the honest backtest: python -m core.backtest_demand
"""
from __future__ import annotations
import argparse
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

from core.load import load_folder
from core.features import build_features
from core.demand import MODEL_PATH, fit_models, predict_bundle, training_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train")
    ap.add_argument("--out", default=MODEL_PATH)
    args = ap.parse_args()

    t0 = time.time()
    print(f"[demand] loading {args.data} ...")
    data = load_folder(args.data)
    print("[demand] building features ...")
    df = training_frame(build_features(data), data["trips"])
    print(f"[demand] training rows: {len(df):,} (trip-outage hours excluded)")

    cutoff = df["ts_local"].max() - pd.Timedelta(days=45)
    tr, va = df[df.ts_local < cutoff], df[df.ts_local >= cutoff]
    pred = predict_bundle(fit_models(tr), va)
    rmse = mean_squared_error(va.load_mw, pred) ** 0.5
    r2 = r2_score(va.load_mw, pred)
    base = np.clip(va["hod_mean"].fillna(va["feeder_mean"]).fillna(df.load_mw.mean()), 0, None)
    print(f"[demand] 45-day HOLDOUT  RMSE={rmse:.4f} MW   R2={r2:.4f}   (n={len(va):,})")
    print(f"[demand] baseline (same-hour 7-day mean) RMSE={mean_squared_error(va.load_mw, base) ** 0.5:.4f} MW")

    bundle = fit_models(df)
    bundle.update(val_rmse=rmse, val_r2=r2)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)
    print(f"[demand] saved {args.out}  ({os.path.getsize(args.out) / 1024:.0f} KB)  in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
