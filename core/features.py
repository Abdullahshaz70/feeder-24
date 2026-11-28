"""core/features.py  --  build the tidy hourly feature table every lane uses.

build_features(data) returns one row per (window_id, feeder_id, ts_local) for the
hours we care about, with calendar + weather + feeder metadata + causal lag/rolling
load features merged in.

Train vs test is detected automatically:
  * TEST  (task_b_rows present): targets = the target-day hours in task_b_rows;
           lag/rolling features are computed from each window's 7-day history.
  * TRAIN (no task_b_rows):      targets = every historical hour where the feeder
           was ON (load_mw not null); features are causal (shifted) so no leakage.

The same code path builds both, which guarantees train/inference feature parity.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

CAT_COLS = ["category", "loss_band", "grid_station"]
FEATURES = [
    "hour", "dow", "month", "is_weekend", "is_holiday", "ramadan",
    "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
    "capacity_mw", "transformer_age_years", "priority_weight",
    "lag_24", "lag_168", "roll_mean_24", "roll_mean_72",
    "hod_mean", "recent_mean_48", "feeder_mean",
] + CAT_COLS


def _mask_shed_pickup(meter: pd.DataFrame, shedding: pd.DataFrame) -> pd.DataFrame:
    """For TRAIN: null the demand target on shed hours and the first hour after a
    shed block (pick-up spike), so the model learns clean baseline demand."""
    if shedding is None or len(shedding) == 0:
        return meter
    m = meter.copy()
    shed = shedding[["feeder_id", "window_id", "ts_local"]].copy()
    shed["is_shed"] = True
    m = m.merge(shed, on=["feeder_id", "window_id", "ts_local"], how="left")
    m["is_shed"] = m["is_shed"].fillna(False)
    # pick-up: first hour after a shed hour = shed shifted +1h, not itself shed
    pk = shed.copy()
    pk["ts_local"] = pk["ts_local"] + pd.Timedelta(hours=1)
    pk = pk.rename(columns={"is_shed": "is_pickup"})
    m = m.merge(pk, on=["feeder_id", "window_id", "ts_local"], how="left")
    m["is_pickup"] = m["is_pickup"].fillna(False) & (~m["is_shed"])
    m.loc[m["is_shed"] | m["is_pickup"], "load_mw"] = np.nan
    return m.drop(columns=["is_shed", "is_pickup"])


def _build_grid(data: dict):
    """Return a continuous hourly grid per (window, feeder) covering history +
    (for test) the target day, with load_mw filled and an is_target flag."""
    meter = data["meter"].copy()
    tb = data.get("task_b_rows")
    test_mode = tb is not None and len(tb) > 0

    if test_mode:
        meter = meter.copy()
        meter["is_target"] = False
        tgt = tb.copy()
        tgt["ts_local"] = pd.to_datetime(tgt["date"]) + pd.to_timedelta(tgt["hour"], unit="h")
        tgt = tgt[["window_id", "feeder_id", "ts_local"]].copy()
        tgt["load_mw"] = np.nan
        tgt["voltage_kv"] = np.nan
        tgt["offline"] = False
        tgt["is_target"] = True
        base = pd.concat([meter, tgt], ignore_index=True)
    else:
        meter = _mask_shed_pickup(meter, data.get("shedding"))
        meter["is_target"] = meter["load_mw"].notna()
        base = meter

    base = base.sort_values(["window_id", "feeder_id", "ts_local"])

    # reindex each (window,feeder) to a full hourly grid so shift(24) = 24h ago
    pieces = []
    for (w, fid), g in base.groupby(["window_id", "feeder_id"], sort=False):
        g = g.set_index("ts_local")
        g = g[~g.index.duplicated(keep="last")]
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full)
        g["window_id"] = w
        g["feeder_id"] = fid
        g["is_target"] = (g["is_target"] == True)  # noqa: E712  (NaN->False, no downcast warning)
        g.index.name = "ts_local"
        pieces.append(g.reset_index())
    grid = pd.concat(pieces, ignore_index=True)
    return grid, test_mode


def _add_lag_features(grid: pd.DataFrame) -> pd.DataFrame:
    g = grid.sort_values(["window_id", "feeder_id", "ts_local"])
    gb = g.groupby(["window_id", "feeder_id"], sort=False)["load_mw"]
    g["lag_24"] = gb.shift(24)
    g["lag_168"] = gb.shift(168)
    g["roll_mean_24"] = gb.shift(1).rolling(24, min_periods=4).mean().reset_index(drop=True)
    g["roll_mean_72"] = gb.shift(1).rolling(72, min_periods=6).mean().reset_index(drop=True)
    g["recent_mean_48"] = gb.shift(1).rolling(48, min_periods=4).mean().reset_index(drop=True)
    g["feeder_mean"] = gb.transform(lambda s: s.shift(1).expanding(min_periods=4).mean())
    # hour-of-day causal mean
    g["hour"] = g["ts_local"].dt.hour
    g["hod_mean"] = (g.groupby(["window_id", "feeder_id", "hour"])["load_mw"]
                       .transform(lambda s: s.shift(1).expanding(min_periods=1).mean()))
    return g


def _add_context(g: pd.DataFrame, data: dict) -> pd.DataFrame:
    g = g.copy()
    g["hour"] = g["ts_local"].dt.hour
    g["dow"] = g["ts_local"].dt.dayofweek
    g["month"] = g["ts_local"].dt.month
    g["is_weekend"] = (g["dow"] >= 5).astype(int)
    g["date"] = g["ts_local"].dt.strftime("%Y-%m-%d")

    cal = data.get("calendar")
    if cal is not None:
        g = g.merge(cal[["date", "is_holiday", "ramadan"]], on="date", how="left")
    g["is_holiday"] = g.get("is_holiday", 0)
    g["ramadan"] = g.get("ramadan", 0)
    g[["is_holiday", "ramadan"]] = g[["is_holiday", "ramadan"]].fillna(0).astype(int)

    w = data.get("weather")
    if w is not None:
        wcols = ["window_id", "ts_local", "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
        g = g.merge(w[wcols], on=["window_id", "ts_local"], how="left")
    for c in ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]:
        if c not in g:
            g[c] = np.nan

    fe = data["feeders"][["feeder_id", "grid_station", "category", "capacity_mw",
                          "transformer_age_years", "loss_band", "priority_weight"]]
    g = g.merge(fe, on="feeder_id", how="left")
    for c in CAT_COLS:
        g[c] = g[c].astype("category")
    return g


def build_features(data: dict) -> pd.DataFrame:
    """Full engineered hourly table (see module docstring)."""
    grid, _ = _build_grid(data)
    grid = _add_lag_features(grid)
    grid = _add_context(grid, data)
    out = grid[grid["is_target"]].copy()
    # fill lag gaps with the feeder/hour baseline so no row is all-NaN
    for c in ["lag_24", "lag_168", "roll_mean_24", "roll_mean_72", "recent_mean_48"]:
        out[c] = out[c].fillna(out["hod_mean"]).fillna(out["feeder_mean"])
    out["hod_mean"] = out["hod_mean"].fillna(out["feeder_mean"])
    return out.reset_index(drop=True)
