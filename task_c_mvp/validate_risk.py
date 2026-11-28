"""Compare the published beam and forecast-error planner on later calendar months.

python -m task_c_mvp.validate_risk --save
"""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from core.demand import fit_models, predict_bundle, training_frame
from core.features import FEATURES, build_features
from core.load import load_folder
from task_c_mvp.plan import DEFAULT_MARGIN, plan_beam
from task_c_mvp.replay import replay_station
from task_c_mvp.risk import MODEL_PATH, calibrate, plan_risk
from task_c_mvp.validate import clean_reference, forecast_day


class Forecaster:
    def __init__(self, bundle):
        self.bundle = bundle

    def predict(self, x):
        return predict_bundle(self.bundle, x)


def day_inputs(data, reference, day, model):
    forecast = forecast_day(data, day, model, data["feeders"].feeder_id)
    history = reference.loc[day - pd.Timedelta(days=7): day - pd.Timedelta(hours=1)]
    typical = history.groupby(history.index.hour).median().fillna(history.median())
    observed = reference.reindex(pd.date_range(day, periods=24, freq="h"))
    observed.index = observed.index.hour
    return forecast, observed.fillna(typical), typical, observed


def evaluate(save):
    data = load_folder("data/train")
    reference = clean_reference(data)
    train = training_frame(build_features(data), data["trips"])
    stations = data["feeders"].set_index("feeder_id").sort_index().groupby("grid_station")
    previous_cols = [c for c in FEATURES if c not in ("feeder_key", "feeder_hour")]
    for month in (4, 6):
        start = pd.Timestamp(2026, month, 1)
        previous = start - pd.DateOffset(months=1)
        calibration_model = Forecaster(fit_models(train[train.ts_local < previous]))
        errors = []
        for day in pd.date_range(previous, start - pd.Timedelta(days=1), freq="2D"):
            pred, actual, _, _ = day_inputs(data, reference, day, calibration_model)
            errors.append(actual - pred)

        stats = {}
        for station, members in stations:
            ids = members.index
            mean, cov = calibrate(np.stack([err[ids].to_numpy() for err in errors]))
            stats[station] = mean, cov
        past = train[train.ts_local < start]
        partner = Forecaster(fit_models(past, previous_cols))
        candidate = Forecaster(fit_models(past))
        totals = defaultdict(lambda: np.zeros(2))
        squared = defaultdict(list)
        june_errors = []
        for day in pd.date_range(start, start + pd.Timedelta(days=28), freq="2D"):
            pred, actual, typical, observed = day_inputs(data, reference, day, candidate)
            if month == 6:
                june_errors.append(actual - pred)
            if day.day < 17:
                continue
            old = forecast_day(data, day, partner, data["feeders"].feeder_id)
            for name, values in (("partner", old), ("candidate", pred)):
                squared[name].extend((values - observed).stack().dropna().pow(2).to_list())
            for station, members in stations:
                ids = members.index
                weight = members.priority_weight.to_numpy()
                critical = members.critical.to_numpy(bool)
                for factor in (.80, .90, 1., 1.10):
                    supply = typical[ids].sum(axis=1).to_numpy() * factor * np.where(np.arange(24)>=17, .85, 1.)
                    for mode, fc in (("partner beam", old), ("candidate beam", pred), ("candidate risk", pred)):
                        inputs = (fc[ids].to_numpy(), supply, weight, critical)
                        commands = (plan_risk(*inputs, *stats[station]) if mode == "candidate risk"
                                    else plan_beam(*inputs, DEFAULT_MARGIN))
                        score = replay_station(actual[ids].to_numpy(), supply, weight, critical, commands)
                        totals[mode] += [score.cost, score.overload_hours]
        print(start.date(), "B RMSE", {k: np.sqrt(np.mean(v)) for k,v in squared.items()},
              "C [cost, overload hours]", dict(totals), flush=True)
        if save and month == 6:
            archive = {}
            for station, members in stations:
                ids = members.index
                archive[f"{station}_ids"] = ids.to_numpy(dtype=str)
                archive[f"{station}_mean"], archive[f"{station}_cov"] = calibrate(
                    np.stack([e[ids].to_numpy() for e in june_errors]))
            MODEL_PATH.parent.mkdir(exist_ok=True)
            np.savez_compressed(MODEL_PATH, **archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    evaluate(parser.parse_args().save)
