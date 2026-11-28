"""core/load.py  --  load + CLEAN any data folder in the data/test layout.

Everyone in the team calls load_folder(). It returns clean DataFrames so no lane
has to re-do the cleaning.

The big cleaning decisions (found during EDA, documented in MODEL_CARD):
  1. Timezone: meter_readings.ts is UTC -> ts_local = ts + 5h (PKT). Everything
     else (weather, logs, calendar, task rows, station supply) is already PKT.
  2. Unit bug: some meters report kW not MW (e.g. F15 reads ~2100 then ~2.1 after
     a swap). No feeder capacity exceeds ~11 MW, so any load > 50 is kW -> /1000.
  3. Offline hours: load==0 AND voltage_kv==0 (7% of rows) = feeder off / dropped
     link, NOT real demand. We null the load there (kept as offline flag).
  4. Outliers: after the unit fix, load > 2.5x capacity (16 rows) -> null.
  5. Duplicate (feeder_id, ts) rows -> keep the mean.
"""
from __future__ import annotations
import os
import pandas as pd
import numpy as np

PKT_OFFSET = pd.Timedelta(hours=5)
CRITICAL = {"F04", "F05", "F08", "F16", "F22"}


def _find(folder: str, name: str) -> str | None:
    """Look for a file in the folder, else its parent (feeders/calendar live at
    the data root while the window files live in data/test)."""
    for cand in (os.path.join(folder, name), os.path.join(folder, "..", name)):
        if os.path.exists(cand):
            return cand
    return None


def _read(folder: str, name: str, **kw) -> pd.DataFrame | None:
    path = _find(folder, name)
    if path is None:
        return None
    return pd.read_csv(path, **kw)


def clean_meter(m: pd.DataFrame, feeders: pd.DataFrame) -> pd.DataFrame:
    """Return meter with: window_id, feeder_id, ts_local, load_mw (clean, NaN if
    offline/outlier), voltage_kv, offline(bool)."""
    m = m.copy()
    if "window_id" not in m.columns:
        m["window_id"] = -1
    m["ts"] = pd.to_datetime(m["ts"])
    m["ts_local"] = m["ts"] + PKT_OFFSET

    # duplicates -> mean
    m = (m.groupby(["window_id", "feeder_id", "ts_local"], as_index=False)
           .agg(load=("load", "mean"), voltage_kv=("voltage_kv", "mean")))

    # unit fix kW -> MW
    load = m["load"].astype(float).copy()
    load = np.where(load > 50, load / 1000.0, load)

    # offline: load==0 & voltage==0
    offline = (m["load"] == 0) & (m["voltage_kv"] == 0)

    # outlier clip vs capacity
    cap = feeders.set_index("feeder_id")["capacity_mw"]
    capv = m["feeder_id"].map(cap)
    outlier = load > (capv * 2.5)

    load_mw = pd.Series(load, index=m.index)
    load_mw[offline.values | outlier.values] = np.nan

    m["load_mw"] = load_mw
    m["offline"] = offline.values
    return m[["window_id", "feeder_id", "ts_local", "load_mw", "voltage_kv", "offline"]]


def _parse_shedding(s: pd.DataFrame) -> pd.DataFrame:
    """shedding_log -> long list of shed (feeder_id, window_id, hour_ts_local)."""
    if s is None or len(s) == 0:
        return pd.DataFrame(columns=["feeder_id", "window_id", "ts_local"])
    s = s.copy()
    if "window_id" not in s.columns:
        s["window_id"] = -1
    d = pd.to_datetime(s["date"], format="%d/%m/%Y", errors="coerce")
    start = pd.to_datetime(d.dt.strftime("%Y-%m-%d") + " " + s["start_time"], errors="coerce")
    end = pd.to_datetime(d.dt.strftime("%Y-%m-%d") + " " + s["end_time"], errors="coerce")
    # end before start -> crosses midnight
    end = end.mask(end < start, end + pd.Timedelta(days=1))
    rows = []
    for fid, w, a, b in zip(s["feeder_id"], s["window_id"], start, end):
        if pd.isna(a) or pd.isna(b):
            continue
        for h in pd.date_range(a.floor("h"), b.ceil("h") - pd.Timedelta(hours=1), freq="h"):
            rows.append((fid, w, h))
    return pd.DataFrame(rows, columns=["feeder_id", "window_id", "ts_local"]).drop_duplicates()


def load_folder(path: str) -> dict:
    """Load + clean a data folder (train or a test/new-window folder).

    Returns dict with keys: feeders, calendar, meter, shedding, trips, weather,
    station_supply, task_a_rows, task_b_rows  (missing files -> None/empty).
    """
    feeders = _read(path, "feeders.csv")
    calendar = _read(path, "calendar.csv")
    meter_raw = _read(path, "meter_readings.csv")
    shedding_raw = _read(path, "shedding_log.csv")
    trips = _read(path, "trip_log.csv")
    weather = _read(path, "weather.csv")
    station_supply = _read(path, "station_supply.csv")
    task_a_rows = _read(path, "task_a_rows.csv")
    task_b_rows = _read(path, "task_b_rows.csv")

    if calendar is not None:
        calendar["date"] = pd.to_datetime(calendar["date"]).dt.strftime("%Y-%m-%d")
    if weather is not None:
        if "window_id" not in weather.columns:
            weather["window_id"] = -1
        weather["ts_local"] = pd.to_datetime(weather["ts_local"])

    meter = clean_meter(meter_raw, feeders) if meter_raw is not None else None
    shedding = _parse_shedding(shedding_raw)

    return {
        "feeders": feeders,
        "calendar": calendar,
        "meter": meter,
        "shedding": shedding,
        "trips": trips,
        "weather": weather,
        "station_supply": station_supply,
        "task_a_rows": task_a_rows,
        "task_b_rows": task_b_rows,
    }
