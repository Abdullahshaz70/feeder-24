"""core/demand.py  --  Task B model: fitting helpers + inference (never retrains).

The forecaster is the average of two LightGBM models with Huber loss:
  * `model`        predicts load_mw directly;
  * `ratio_model`  predicts load_mw / feeder_mean (7-day mean), then rescales.
Chosen on the honest day-ahead backtest (core/backtest_demand.py):
single L2 model 0.491 MW -> this pair 0.474 MW.
"""
from __future__ import annotations
import os
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from core.features import build_features, FEATURES, CAT_COLS

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "demand.pkl")
CAT = CAT_COLS
SCALE_FLOOR = 0.2  # MW; keeps the ratio target stable for nearly idle feeders
PARAMS = dict(objective="huber", alpha=1.5, n_estimators=500, learning_rate=0.05, num_leaves=64,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=40,
              random_state=42, n_jobs=-1, verbosity=-1)


def _X(feats: pd.DataFrame, cols) -> pd.DataFrame:
    x = feats[list(cols)].copy()
    for c in CAT:
        if c in x.columns:
            x[c] = x[c].astype("category")
    return x


def trip_hours(trips: pd.DataFrame | None) -> pd.MultiIndex:
    """(feeder_id, hour) pairs touched by an unplanned outage. Metered load there is
    below true demand, so these hours are dropped from the training target."""
    rows = []
    if trips is not None:
        for t in trips.itertuples():
            a = pd.to_datetime(t.trip_time, errors="coerce")
            b = pd.to_datetime(t.restored_time, errors="coerce")
            if pd.isna(a) or pd.isna(b) or b < a:
                continue
            for h in pd.date_range(a.floor("h"), b.ceil("h") - pd.Timedelta(hours=1), freq="h"):
                rows.append((t.feeder_id, h))
    return pd.MultiIndex.from_tuples(rows, names=["feeder_id", "ts_local"]).unique()


def training_frame(feats: pd.DataFrame, trips: pd.DataFrame | None) -> pd.DataFrame:
    """Rows with a clean demand target: load known, not in a trip outage."""
    df = feats.dropna(subset=["load_mw"])
    tripped = pd.MultiIndex.from_arrays([df.feeder_id, df.ts_local]).isin(trip_hours(trips))
    return df[~tripped]


def fit_models(train: pd.DataFrame, features=FEATURES) -> dict:
    categories = [c for c in CAT if c in features]
    model = lgb.LGBMRegressor(**PARAMS).fit(_X(train, features), train.load_mw, categorical_feature=categories)
    scale = train.feeder_mean.clip(lower=SCALE_FLOOR)
    ok = scale.notna()
    ratio = lgb.LGBMRegressor(**PARAMS).fit(_X(train[ok], features), (train.load_mw / scale)[ok],
                                            categorical_feature=categories)
    return {"model": model, "ratio_model": ratio, "features": list(features)}


def predict_bundle(bundle: dict, feats: pd.DataFrame) -> np.ndarray:
    X = _X(feats, bundle["features"])
    pred = bundle["model"].predict(X)
    if "ratio_model" in bundle:
        scale = feats["feeder_mean"].clip(lower=SCALE_FLOOR).to_numpy()
        ratio_pred = bundle["ratio_model"].predict(X) * scale
        pred = np.where(np.isnan(ratio_pred), pred, (pred + ratio_pred) / 2)
    return np.clip(pred, 0, None)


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
    feats = feats.copy()
    if bundle is None:
        # safe fallback so the pipeline always produces a valid submission
        feats["demand_mw"] = feats["hod_mean"].fillna(feats["feeder_mean"]).fillna(3.0)
    else:
        feats["demand_mw"] = predict_bundle(bundle, feats)

    feats["date"] = feats["ts_local"].dt.strftime("%Y-%m-%d")
    feats["hour"] = feats["ts_local"].dt.hour
    key = ["window_id", "feeder_id", "date", "hour"]
    out = tb.merge(feats[key + ["demand_mw"]], on=key, how="left")
    out["demand_mw"] = out["demand_mw"].fillna(3.0).clip(lower=0)
    return out[["row_id", "demand_mw"]]
