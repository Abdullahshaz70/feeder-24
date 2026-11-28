"""Task A inference. Run standalone with python -m task_a.model."""
import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

from task_a.features import build_blocks


MODEL_PATH = Path(__file__).parent / "models" / "trip.pkl"


def predict_trip(data, feats):
    rows = data["task_a_rows"]
    bundle = joblib.load(MODEL_PATH)
    inputs = build_blocks(data, feats, rows)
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
