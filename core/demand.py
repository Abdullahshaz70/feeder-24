"""core/demand.py  --  Task B inference. Loads the trained model, never retrains."""
from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
from core.features import build_features, FEATURES

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "demand.pkl")


def _load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def predict_demand(data: dict, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return DataFrame[row_id, demand_mw] aligned to data['task_b_rows']."""
    tb = data["task_b_rows"].copy()
    if feats is None:
        feats = build_features(data)

    bundle = _load_model()
    if bundle is None:
        # safe fallback so the pipeline always produces a valid submission
        feats = feats.copy()
        feats["demand_mw"] = feats["hod_mean"].fillna(feats["feeder_mean"]).fillna(3.0)
    else:
        model, cols = bundle["model"], bundle["features"]
        X = feats[cols].copy()
        for c in ["category", "loss_band", "grid_station"]:
            if c in X.columns:
                X[c] = X[c].astype("category")
        feats = feats.copy()
        feats["demand_mw"] = np.clip(model.predict(X), 0, None)

    feats["date"] = feats["ts_local"].dt.strftime("%Y-%m-%d")
    feats["hour"] = feats["ts_local"].dt.hour
    key = ["window_id", "feeder_id", "date", "hour"]
    out = tb.merge(feats[key + ["demand_mw"]], on=key, how="left")
    out["demand_mw"] = out["demand_mw"].fillna(3.0).clip(lower=0)
    return out[["row_id", "demand_mw"]]
