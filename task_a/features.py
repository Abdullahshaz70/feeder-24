"""Build one midnight forecast row per feeder, local date and six-hour block."""
import numpy as np
import pandas as pd


BLOCK_KEY = ["window_id", "feeder_id", "date", "block"]
WEATHER = ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
CATEGORICAL = ["feeder_id", "category", "grid_station", "loss_band"]


def training_rows(labels):
    """The last completed block's archive entry is our midnight snapshot proxy."""
    rows = labels.copy()
    rows["date"] = pd.to_datetime(rows["date"])
    prior = rows.loc[rows["block"].eq(3), ["feeder_id", "date", "complaints_24h"]].copy()
    prior["date"] += pd.Timedelta(days=1)
    rows = rows.drop(columns="complaints_24h").merge(
        prior, on=["feeder_id", "date"], how="left", validate="many_to_one"
    )
    rows["window_id"] = -1
    return rows


def _weather_blocks(data, feats):
    # Weather is city-wide. Deduplicate across feeders before aggregation. Core's
    # demand training grid can omit offline hours, so fill gaps from the weather file.
    key = ["window_id", "ts_local"]
    weather = pd.concat([feats[key + WEATHER], data["weather"][key + WEATHER]])
    weather = weather.drop_duplicates(key).copy()
    weather["date"] = weather["ts_local"].dt.normalize()
    weather["block"] = weather["ts_local"].dt.hour // 6
    return weather.groupby(["window_id", "date", "block"]).agg(
        temp_mean=("temp_c", "mean"), temp_peak=("temp_c", "max"),
        humidity_mean=("humidity", "mean"), wind_peak=("wind_kmh", "max"),
        rain_total=("rain_mm", "sum"), cloud_mean=("cloud_pct", "mean")
    ).reset_index()


def _meter_history(rows, data):
    """Use exact calendar-day offsets. Dropped readings must never extend a window."""
    meter = data["meter"].copy()
    meter["date"] = meter["ts_local"].dt.normalize()
    meter["block"] = meter["ts_local"].dt.hour // 6
    capacity = data["feeders"].set_index("feeder_id")["capacity_mw"]
    meter["util"] = meter["load_mw"] / meter["feeder_id"].map(capacity)
    meter["voltage"] = meter["voltage_kv"].where(meter["voltage_kv"].gt(0))
    bins = meter.groupby(BLOCK_KEY).agg(
        util_mean=("util", "mean"), util_peak=("util", "max"),
        volts_min=("voltage", "min"), volts_mean=("voltage", "mean"),
        offline=("offline", "mean")
    )
    lags = []
    for lag in range(1, 8):
        keys = rows[BLOCK_KEY].copy()
        keys["date"] -= pd.Timedelta(days=lag)
        history = bins.reindex(pd.MultiIndex.from_frame(keys))
        history.index = rows.index
        lags.append(history)
    week = pd.concat(lags).groupby(level=0).mean().add_suffix("_same_block_7d")
    previous = lags[0].add_suffix("_same_block_1d")

    # Recent overnight voltage/load can signal deterioration across all four forecasts.
    evening = bins.add_suffix("_last_evening").reset_index()
    evening = evening.loc[evening["block"].eq(3)].drop(columns="block")
    evening["date"] += pd.Timedelta(days=1)
    keys = ["window_id", "feeder_id", "date"]
    last = evening.set_index(keys).reindex(pd.MultiIndex.from_frame(rows[keys]))
    last.index = rows.index
    return pd.concat([previous, week, last], axis=1)


def _trip_history(rows, trips):
    """Count starts strictly before target midnight, within this feeder and window."""
    names = ["trips_6h", "trips_24h", "trips_72h", "trips_7d", "trips_same_block_7d"]
    out = pd.DataFrame(0, index=rows.index, columns=names)
    out["hours_since_trip"] = 168.0
    if trips is None or trips.empty:
        return out
    trips = trips.copy()
    if "window_id" not in trips:
        trips["window_id"] = -1
    trips["start"] = pd.to_datetime(trips["trip_time"], errors="coerce")
    trips = trips.dropna(subset=["start"]).drop_duplicates(["window_id", "feeder_id", "start"])
    key = ["window_id", "feeder_id"]
    events = trips.sort_values("start").groupby(key)["start"]
    for group, subset in rows.groupby(key, sort=False):
        if group not in events.groups:
            continue
        starts = events.get_group(group)
        minutes = starts.to_numpy(dtype="datetime64[m]").astype("int64")
        midnight = subset["date"].to_numpy(dtype="datetime64[m]").astype("int64")
        before = minutes.searchsorted(midnight)
        for hours, name in zip((6, 24, 72, 168), names):
            out.loc[subset.index, name] = before - minutes.searchsorted(midnight - hours * 60)
        age = (midnight - minutes[np.maximum(before - 1, 0)]) / 60.0
        out.loc[subset.index, "hours_since_trip"] = np.where(before, np.minimum(age, 168), 168)
        event_blocks = starts.dt.hour.to_numpy() // 6
        for block, targets in subset.groupby("block"):
            same = minutes[event_blocks == block]
            day = targets["date"].to_numpy(dtype="datetime64[m]").astype("int64")
            out.loc[targets.index, names[-1]] = same.searchsorted(day) - same.searchsorted(day - 7*1440)
    return out


FORECAST = ["fc_util_mean", "fc_util_peak", "fc_vs_hist"]


def target_hours(feats, rows):
    """Feature rows for the dates being forecast, per window (drops history days)."""
    keys = rows[["window_id", "date"]].drop_duplicates().copy()
    keys["date"] = pd.to_datetime(keys["date"])
    day = feats[["window_id"]].assign(date=feats["ts_local"].dt.normalize())
    return feats.loc[day.merge(keys, on=["window_id", "date"], how="left", indicator=True)
                     ["_merge"].eq("both").to_numpy()]


def add_forecast(frame, rows, feats, feeders, predicted):
    """Day-ahead Task B forecast for the target block, as a share of feeder capacity.

    `predicted` is aligned with `feats` (hourly demand forecasts made with history up to
    the previous midnight). Training passes out-of-fold forecasts so the feature is as
    noisy in training as it is at test time.
    """
    capacity = feeders.set_index("feeder_id")["capacity_mw"]
    feeder = feats["feeder_id"].astype(str)
    hourly = pd.DataFrame({
        "window_id": feats["window_id"].to_numpy(), "feeder_id": feeder.to_numpy(),
        "date": feats["ts_local"].dt.normalize().to_numpy(),
        "block": (feats["ts_local"].dt.hour // 6).to_numpy(),
        "util": np.asarray(predicted, dtype=float) / feeder.map(capacity).to_numpy(),
    })
    blocks = hourly.groupby(BLOCK_KEY)["util"].agg(fc_util_mean="mean", fc_util_peak="max")
    keys = rows[BLOCK_KEY].copy()
    keys["feeder_id"] = keys["feeder_id"].astype(str)
    keys["date"] = pd.to_datetime(keys["date"])
    joined = blocks.reindex(pd.MultiIndex.from_frame(keys))
    frame = frame.copy()
    frame["fc_util_mean"] = joined["fc_util_mean"].to_numpy()
    frame["fc_util_peak"] = joined["fc_util_peak"].to_numpy()
    frame["fc_vs_hist"] = frame["fc_util_peak"] - frame["util_peak_same_block_7d"]
    return frame


def build_blocks(data, feats, rows):
    """Return model inputs in the exact order of the supplied Task A rows."""
    rows = rows.reset_index(drop=True).copy()
    rows["date"] = pd.to_datetime(rows["date"])
    meta = ["feeder_id", "category", "grid_station", "loss_band", "capacity_mw", "transformer_age_years"]
    frame = rows.merge(data["feeders"][meta], on="feeder_id", how="left", validate="many_to_one")
    frame = frame.merge(_weather_blocks(data, feats), on=["window_id", "date", "block"],
                        how="left", validate="many_to_one")
    calendar = data["calendar"].copy()
    calendar["date"] = pd.to_datetime(calendar["date"])
    frame = frame.merge(calendar[["date", "is_holiday", "ramadan"]], on="date",
                        how="left", validate="many_to_one")
    frame["weekend"] = frame["date"].dt.dayofweek.ge(5).astype(int)
    frame = pd.concat([frame, _meter_history(rows, data), _trip_history(rows, data["trips"])], axis=1)
    frame[CATEGORICAL] = frame[CATEGORICAL].astype("category")
    return frame.drop(columns=["row_id", "date", "window_id", "trip"], errors="ignore")
