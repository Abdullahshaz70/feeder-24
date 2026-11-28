"""Task A inference. Run standalone with python -m task_a.model."""
import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

from task_a.features import FORECAST, add_forecast, build_blocks, target_hours


MODEL_PATH = Path(__file__).parent / "models" / "trip.pkl"


def predict_trip(data, feats):
    rows = data["task_a_rows"]
    bundle = joblib.load(MODEL_PATH)
    inputs = build_blocks(data, feats, rows)
    if any(name in bundle["features"] for name in FORECAST):
        # The shipped Task B model supplies the target-day load forecast. Loaded through
        # core.demand so a caller that substitutes this module's joblib is unaffected.
        from core import demand
        hours = target_hours(feats, rows)
        inputs = add_forecast(inputs, rows, hours, data["feeders"],
                              demand.predict_bundle(demand._load_model(), hours))
    model = lgb.Booster(model_str=bundle["model"])
    probability = model.predict(inputs[bundle["features"]], num_threads=2)
    return pd.DataFrame({
        "row_id": rows["row_id"].to_numpy(),
        "trip_prob": probability,
        "trip_flag": (probability >= bundle["threshold"]).astype(int),
    })


def main():
    from core.features import build_features
    from core.load import load_folder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/test")
    parser.add_argument("--out", type=Path, default=Path("outputs/submission_a.csv"))
    args = parser.parse_args()
    data = load_folder(args.input)
    result = predict_trip(data, build_features(data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"Wrote {len(result):,} trip-risk predictions to {args.out}")


if __name__ == "__main__":
    main()
