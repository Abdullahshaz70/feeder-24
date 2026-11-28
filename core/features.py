"""core/features.py  --  build the tidy hourly feature table every lane uses.

build_features(data) returns one row per (window_id, feeder_id, ts_local) for the
hours we care about, with calendar + weather + feeder metadata + load-history
features merged in.

Train vs test is detected automatically:
  * TEST  (task_b_rows present): targets = the target-day hours in task_b_rows,
           history = each window's 7 days before the target day.
  * TRAIN (no task_b_rows):      targets = every historical hour where the feeder
           was ON and not shed / picking up (clean demand).

DAY-AHEAD PARITY (important): the test gives 7 days of history and asks for all
24 hours of the next day. So every load feature for an hour on day D uses ONLY
loads up to 23:00 of day D-1 and no more than 7 days back. Train rows are built
the same way, so the model never learns from information the test cannot give.
(An earlier version used rolling means that included same-day hours: validation
looked like RMSE 0.63, but an honest day-ahead backtest gave 1.03.)

Shed hours and the first hour after a shed block (pick-up spike) are nulled in
the history of BOTH train and test, so lag features describe clean demand.
"""
from __future__ import annotations
import warnings
import pandas as pd
import numpy as np

CAT_COLS = ["category", "loss_band", "grid_station", "feeder_key", "feeder_hour"]
LAG_DAYS = [1, 2, 3, 7]
FEATURES = [
    "hour", "dow", "month", "is_weekend", "is_holiday", "ramadan",
    "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct", "temp_delta_24",
    "capacity_mw", "transformer_age_years", "priority_weight",
    "lag_24", "lag_48", "lag_72", "lag_168",
    "hod_mean", "hod_max", "feeder_mean", "feeder_std", "yday_mean", "yday_max",
] + CAT_COLS


def _mask_shed_pickup(meter: pd.DataFrame, shedding: pd.DataFrame) -> pd.DataFrame:
    """Null load on shed hours and on the first hour after a shed block (pick-up
    spike), so history and targets describe clean demand."""
    if shedding is None or len(shedding) == 0:
        return meter
    m = meter.copy()
    shed = shedding[["feeder_id", "window_id", "ts_local"]].copy()
    shed["is_shed"] = True
    m = m.merge(shed, on=["feeder_id", "window_id", "ts_local"], how="left")
    m["is_shed"] = m["is_shed"].eq(True)
    pk = shed.copy()
    pk["ts_local"] = pk["ts_local"] + pd.Timedelta(hours=1)
    pk = pk.rename(columns={"is_shed": "is_pickup"})
    m = m.merge(pk, on=["feeder_id", "window_id", "ts_local"], how="left")
    m["is_pickup"] = m["is_pickup"].eq(True) & (~m["is_shed"])
    m.loc[m["is_shed"] | m["is_pickup"], "load_mw"] = np.nan
    return m.drop(columns=["is_shed", "is_pickup"])


def _build_grid(data: dict):
    """Continuous hourly grid per (window, feeder) covering history + (for test)
    the target day, with clean load_mw and an is_target flag."""
    meter = _mask_shed_pickup(data["meter"].copy(), data.get("shedding"))
    tb = data.get("task_b_rows")
    test_mode = tb is not None and len(tb) > 0

    if test_mode:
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
        meter["is_target"] = meter["load_mw"].notna()
        base = meter

    base = base.sort_values(["window_id", "feeder_id", "ts_local"])
    pieces = []
    for (w, fid), g in base.groupby(["window_id", "feeder_id"], sort=False):
        g = g.set_index("ts_local")
        g = g[~g.index.duplicated(keep="last")]
        start = g.index.min().normalize()                      # whole days, so day stats line up
        end = g.index.max().normalize() + pd.Timedelta(hours=23)
        g = g.reindex(pd.date_range(start, end, freq="h"))
        g["window_id"] = w
        g["feeder_id"] = fid
        g["is_target"] = (g["is_target"] == True)  # noqa: E712  (NaN -> False)
        g.index.name = "ts_local"
        pieces.append(g.reset_index())
    return pd.concat(pieces, ignore_index=True), test_mode


def _add_lag_features(grid: pd.DataFrame) -> pd.DataFrame:
    """Day-ahead load features: everything comes from days D-1 .. D-7."""
    g = grid.sort_values(["window_id", "feeder_id", "ts_local"]).reset_index(drop=True)
    gb = g.groupby(["window_id", "feeder_id"], sort=False)["load_mw"]

    # same hour on previous days (grid is continuous hourly, so shift(24k) = k days ago)
    for k in LAG_DAYS:
        g[f"lag_{24 * k}"] = gb.shift(24 * k)
    same_hour = np.column_stack([gb.shift(24 * k) for k in range(1, 8)])
    with warnings.catch_warnings():                          # all-NaN rows -> NaN, silently
        warnings.simplefilter("ignore", RuntimeWarning)
        g["hod_mean"] = np.nanmean(same_hour, axis=1)        # same hour, last 7 days
        g["hod_max"] = np.nanmax(same_hour, axis=1)

    # whole-day statistics as of the previous midnight
    g["day"] = g["ts_local"].dt.normalize()
    day = (g.groupby(["window_id", "feeder_id", "day"], sort=False)["load_mw"]
             .agg(d_mean="mean", d_max="max", d_sum="sum", d_n="count", d_sq=lambda s: (s ** 2).sum())
             .reset_index())
    dg = day.groupby(["window_id", "feeder_id"], sort=False)
    day["yday_mean"] = dg["d_mean"].shift(1)
    day["yday_max"] = dg["d_max"].shift(1)
    roll = lambda col: dg[col].transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum())
    n, tot, sq = roll("d_n"), roll("d_sum"), roll("d_sq")
    day["feeder_mean"] = tot / n.replace(0, np.nan)          # mean of last 7 days
    day["feeder_std"] = np.sqrt((sq / n.replace(0, np.nan) - day["feeder_mean"] ** 2).clip(lower=0))
    g = g.merge(day[["window_id", "feeder_id", "day", "yday_mean", "yday_max", "feeder_mean", "feeder_std"]],
                on=["window_id", "feeder_id", "day"], how="left")
    return g.drop(columns=["day"])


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
    for c in ["is_holiday", "ramadan"]:
        if c not in g:
            g[c] = 0
    g[["is_holiday", "ramadan"]] = g[["is_holiday", "ramadan"]].fillna(0).astype(int)

    wcols = ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
    w = data.get("weather")
    if w is not None:
        w = w.drop_duplicates(["window_id", "ts_local"])
        g = g.merge(w[["window_id", "ts_local"] + wcols], on=["window_id", "ts_local"], how="left")
        prev = w[["window_id", "ts_local", "temp_c"]].rename(columns={"temp_c": "temp_prev"})
        prev["ts_local"] = prev["ts_local"] + pd.Timedelta(hours=24)
        g = g.merge(prev, on=["window_id", "ts_local"], how="left")
        g["temp_delta_24"] = g["temp_c"] - g["temp_prev"]
        g = g.drop(columns=["temp_prev"])
    for c in wcols + ["temp_delta_24"]:
        if c not in g:
            g[c] = np.nan

    fe = data["feeders"][["feeder_id", "grid_station", "category", "capacity_mw",
                          "transformer_age_years", "loss_band", "priority_weight"]]
    g = g.merge(fe, on="feeder_id", how="left")
    g["feeder_key"] = g["feeder_id"]
    g["feeder_hour"] = g["feeder_id"].astype(str) + "_" + g["hour"].astype(str)
    for c in CAT_COLS:
        g[c] = g[c].astype("category")
    return g


def build_features(data: dict) -> pd.DataFrame:
    """Full engineered hourly table (see module docstring). Missing history stays
    NaN; LightGBM handles it natively, identically in train and test."""
    grid, _ = _build_grid(data)
    grid = _add_lag_features(grid)
    grid = _add_context(grid, data)
    return grid[grid["is_target"]].reset_index(drop=True)
