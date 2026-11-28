"""Historical Task C replay. Run python -m task_c_mvp.validate from the repo root."""
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from core.features import FEATURES, _mask_shed_pickup, build_features
from core.load import load_folder
from task_c_mvp.plan import plan_station
from task_c_mvp.replay import replay_station

MARGINS = (0, .025, .05, .075, .10, .125, .15)
CUTOFF = pd.Timestamp("2026-06-01")


def clean_reference(data):
    meter = _mask_shed_pickup(data["meter"], data["shedding"])
    # Remove partial-hour trips and restoration hours from the demand proxy.
    for fid, group in data["trips"].groupby("feeder_id"):
        intervals = set()
        for row in group.itertuples():
            start = pd.Timestamp(row.trip_time).floor("h")
            end = pd.Timestamp(row.restored_time).ceil("h")
            intervals.update(pd.date_range(start, end, freq="h"))
        meter.loc[meter.feeder_id.eq(fid) & meter.ts_local.isin(intervals), "load_mw"] = np.nan
    return meter.pivot(index="ts_local", columns="feeder_id", values="load_mw")


def forecast_day(data, day, model, ids):
    start = day - pd.Timedelta(days=7)
    window = data.copy()
    meter = data["meter"]
    window["meter"] = meter[meter.ts_local.between(start, day, inclusive="left")]
    window["task_b_rows"] = pd.MultiIndex.from_product(
        [ids, range(24)], names=["feeder_id", "hour"]
    ).to_frame(index=False).assign(date=str(day.date()), window_id=-1)
    feats = build_features(window)
    feats["prediction"] = model.predict(feats[FEATURES]).clip(min=0)
    return feats.pivot(index="hour", columns="feeder_id", values="prediction")


def scenarios(data, reference, day, model):
    metadata = data["feeders"].set_index("feeder_id")
    forecast = forecast_day(data, day, model, metadata.index)
    history = reference.loc[day-pd.Timedelta(days=7):day-pd.Timedelta(hours=1)]
    profile = history.groupby(history.index.hour).median().fillna(history.median())
    actual = reference.reindex(pd.date_range(day, periods=24, freq="h"))
    actual.index = actual.index.hour
    measured = actual.notna().to_numpy().mean()
    actual = actual.fillna(profile)
    if actual.isna().any().any() or profile.isna().any().any():
        raise ValueError("Insufficient historical coverage for this validation day")
    for _, group in metadata.groupby("grid_station"):
        ids = group.index
        base = profile[ids].sum(axis=1).to_numpy()
        evening = np.arange(24) >= 17
        # Three predeclared scenarios relative to the preceding week's typical demand.
        for factor in (.90, 1., 1.10):
            supply = base * factor * np.where(evening, .85, 1.0)
            yield (forecast[ids].to_numpy(), actual[ids].to_numpy(), supply,
                   group.priority_weight.to_numpy(), group.critical.to_numpy(bool), measured)


def main():
    data = load_folder(str(Path("data/train")))
    ref = clean_reference(data)
    training = data.copy()
    training["meter"] = data["meter"].loc[data["meter"].ts_local < CUTOFF]
    feats = build_features(training)
    # Fit a separate historical forecaster. The shipped model has seen all of June.
    model = lgb.LGBMRegressor(n_estimators=250, num_leaves=64, learning_rate=.05,
                              random_state=42, verbosity=-1, n_jobs=4)
    model.fit(feats[FEATURES], feats.load_mw)
    chosen = None
    for label, days in [("selection", range(1, 16, 2)), ("holdout", range(17, 31, 2))]:
        totals = defaultdict(float)
        trips = defaultdict(int)
        coverage = []
        for day_number in days:
            day = pd.Timestamp(2026, 6, day_number)
            for predicted, actual, supply, weights, critical, observed in scenarios(data, ref, day, model):
                coverage.append(observed)
                for margin in ((None,) + MARGINS if chosen is None else (None, chosen)):
                    command = (np.zeros_like(actual, dtype=bool) if margin is None else
                               plan_station(predicted, supply, weights, critical, margin))
                    replay = replay_station(actual, supply, weights, critical, command)
                    totals[margin] += replay.cost
                    trips[margin] += replay.overload_hours
        print(f"{label}: {len(days)} dates, {len(coverage)} station-day scenarios, "
              f"observed demand {np.mean(coverage):.1%}")
        for margin, cost in totals.items():
            print(f"margin={margin} total_cost={cost:.2f} overloaded_station_hours={trips[margin]}")
        if chosen is None:
            chosen = min(MARGINS, key=totals.get)
            print(f"Selected margin {chosen}")


if __name__ == "__main__":
    main()
