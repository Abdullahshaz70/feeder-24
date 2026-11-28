"""Read-only FEEDER-24 integration. All shared code executes on the laptop."""
from functools import lru_cache
from pathlib import Path
from types import FunctionType, SimpleNamespace
import json
import logging
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOG = logging.getLogger("uvicorn.error")


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=8))


def bind_loaders(function, **bindings):
    """Run original inference code with instance-local, preloaded dependencies."""
    return FunctionType(function.__code__, {**function.__globals__, **bindings},
                        function.__name__, function.__defaults__, function.__closure__)


class Pipeline:
    def __init__(self):
        self.errors = {}
        self.importance = {}
        self.windows = []
        self.feeders = []
        self.data = None
        self.forecast = self.risk = self.plan = None
        self.threshold = None
        try:
            from core.load import load_folder
            folder = os.environ.get("FEEDER_DATA_DIR", str(ROOT / "data/test"))
            self.data = load_folder(folder)
            self.feeders = records(self.data["feeders"][["feeder_id", "grid_station", "category",
                                                         "critical", "capacity_mw"]])
            self.windows = records(self.data["task_b_rows"][["window_id", "date"]].drop_duplicates())
            from core.features import build_features
            features = build_features(self.data)
        except Exception:
            self.failed("inputs")
            return
        try:
            from core import demand
            bundle = demand._load_model()
            if bundle is None:
                raise FileNotFoundError("Demand model is absent")
            self.demand_bundle = bundle
            result = bind_loaders(demand.predict_demand, _load_model=lambda: bundle)(self.data, features)
            self.forecast = self.data["task_b_rows"].merge(result, on="row_id", validate="1:1")
            self.add_importance("demand", bundle["features"], bundle["model"].booster_)
        except Exception:
            self.failed("demand")
        try:
            from task_a import model
            bundle = model.joblib.load(model.MODEL_PATH)
            self.trip_booster = model.lgb.Booster(model_str=bundle["model"])
            result = bind_loaders(model.predict_trip,
                                  joblib=SimpleNamespace(load=lambda _: bundle),
                                  lgb=SimpleNamespace(Booster=lambda **_: self.trip_booster))(self.data, features)
            self.risk = self.data["task_a_rows"].merge(result, on="row_id", validate="1:1")
            self.threshold = bundle["threshold"]
            self.add_importance("trip", bundle["features"], self.trip_booster)
        except Exception:
            self.failed("trip")
        if self.forecast is not None:
            try:
                from task_c_mvp.plan import make_plan
                decisions = make_plan(self.forecast, self.data["station_supply"], self.data["feeders"])
                self.plan = self.forecast.merge(decisions, on="row_id", validate="1:1")
            except Exception:
                self.failed("plan")
        else:
            self.errors["plan"] = "Requires the demand forecast."

    def failed(self, component):
        LOG.exception("Unavailable component: %s", component)
        self.errors[component] = "Unavailable. Check the local backend log."

    def add_importance(self, key, names, booster):
        gains = booster.feature_importance(importance_type="gain")
        self.importance[key] = sorted(
            [{"feature": name, "gain_pct": float(value / gains.sum() * 100) if gains.sum() else 0}
             for name, value in zip(names, gains, strict=True)], key=lambda row: -row["gain_pct"])

    @lru_cache(maxsize=96)
    def view(self, window, station):
        feeders = [f for f in self.feeders if f["grid_station"] == station]
        ids = [f["feeder_id"] for f in feeders]

        def subset(frame, cols):
            if frame is None:
                return []
            return records(frame.loc[(frame.window_id == window) & frame.feeder_id.isin(ids), cols])

        supply = self.data["station_supply"]
        supply_rows = []
        if supply is not None:
            supply_rows = records(supply.loc[(supply.window_id == window) & (supply.grid_station == station),
                                             ["hour", "available_mw"]])
        return {"station": station, "window": window, "feeders": feeders, "supply": supply_rows,
                "forecast": subset(self.forecast, ["feeder_id", "hour", "demand_mw"]),
                "risk": subset(self.risk, ["feeder_id", "block", "trip_prob", "trip_flag"]),
                "plan": subset(self.plan, ["feeder_id", "hour", "shed"]), "errors": self.errors}

    @lru_cache(maxsize=32)
    def scenario(self, window, station, supply_pct):
        from task_c_mvp.plan import make_plan
        feeders = self.data["feeders"].query("grid_station == @station")
        forecasts = self.forecast.loc[(self.forecast.window_id == window) &
                                      self.forecast.feeder_id.isin(feeders.feeder_id)]
        supply = self.data["station_supply"].query("window_id == @window and grid_station == @station").copy()
        supply["available_mw"] *= supply_pct / 100
        plan = make_plan(forecasts, supply, feeders)
        return records(forecasts.merge(plan, on="row_id")[["feeder_id", "hour", "shed"]])
