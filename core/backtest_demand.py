"""core/backtest_demand.py -- honest day-ahead backtest for Task B.

    python -m core.backtest_demand

Mimics the test exactly: for each held-out day, rebuild a test-style window
(7 days of history, all 24 hours of the next day to predict) and score against
clean demand (shed, pick-up and trip-outage hours removed, since the brief defines
demand as the load if the feeder had stayed on). The model is fitted with the
same code as the shipped one (core.demand.fit_models) on data before the cutoff.
"""
import time
import warnings
import numpy as np
import pandas as pd

from core.load import load_folder
from core.features import build_features, _mask_shed_pickup
from core.demand import fit_models, predict_bundle, training_frame, trip_hours

warnings.filterwarnings("ignore")


def main():
    t0 = time.time()
    data = load_folder("data/train")
    truth = _mask_shed_pickup(data["meter"], data["shedding"]).dropna(subset=["load_mw"])
    truth = truth.set_index(["feeder_id", "ts_local"])["load_mw"]
    truth = truth[~truth.index.isin(trip_hours(data["trips"]))]

    feats = build_features(data)
    cutoff = feats.ts_local.max().normalize() - pd.Timedelta(days=45)
    bundle = fit_models(training_frame(feats[feats.ts_local < cutoff], data["trips"]))

    ids = data["feeders"].feeder_id.tolist()
    days = pd.date_range(cutoff + pd.Timedelta(days=7), feats.ts_local.max().normalize() - pd.Timedelta(days=1),
                         freq="2D")
    errs = []
    for day in days:
        w = dict(data)
        m = data["meter"]
        w["meter"] = m[(m.ts_local >= day - pd.Timedelta(days=7)) & (m.ts_local < day)]
        w["task_b_rows"] = pd.DataFrame([(i, -1, f, str(day.date()), h) for i, (f, h) in
                                         enumerate((f, h) for f in ids for h in range(24))],
                                        columns=["row_id", "window_id", "feeder_id", "date", "hour"])
        f = build_features(w)
        f["pred"] = predict_bundle(bundle, f)
        f["actual"] = truth.reindex(pd.MultiIndex.from_arrays([f.feeder_id, f.ts_local])).to_numpy()
        f = f.dropna(subset=["actual"])
        errs.append((f.pred - f.actual).to_numpy())
    e = np.concatenate(errs)
    print(f"Task B day-ahead backtest: {len(days)} held-out days, {len(e):,} feeder-hours, "
          f"RMSE {np.sqrt(np.mean(e ** 2)):.4f} MW  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
