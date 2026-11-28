"""Generate all three FEEDER-24 submissions from one input folder."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from core.demand import MODEL_PATH, predict_demand
from core.features import build_features
from core.load import load_folder
from task_a.model import predict_trip
from task_c_mvp.plan import make_plan


def generate_submissions(folder):
    """Return A, B, C DataFrames in input row order for both CLI and UI callers."""
    data = load_folder(str(folder))
    if not Path(MODEL_PATH).is_file():
        raise FileNotFoundError(f"Missing saved demand model: {MODEL_PATH}")
    features = build_features(data)
    risk = predict_trip(data, features)
    demand = predict_demand(data, features)
    for result, source in [(risk, data["task_a_rows"]), (demand, data["task_b_rows"])]:
        if not result.row_id.is_unique or not result.row_id.equals(source.row_id):
            raise ValueError("Model output IDs do not match input rows")
    if (not risk.trip_prob.between(0, 1).all() or not risk.trip_flag.isin([0, 1]).all()
            or not np.isfinite(demand.demand_mw).all() or (demand.demand_mw < 0).any()):
        raise ValueError("Invalid model output")
    plan = make_plan(demand, data["station_supply"], data["feeders"], task_b_rows=data["task_b_rows"])
    return risk, demand, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    results = generate_submissions(args.input)
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as staging:
        for name, result in zip("abc", results):
            result.to_csv(Path(staging) / f"submission_{name}.csv", index=False)
        for path in sorted(Path(staging).iterdir()):
            path.replace(args.out / path.name)
    print(f"Wrote A/B/C rows {[len(result) for result in results]} in {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()
