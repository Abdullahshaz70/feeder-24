"""Train, select and validate the day-ahead trip model from the train folder only."""
import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.features import build_features
from core.load import load_folder
from core.demand import fit_models, predict_bundle, training_frame
from task_a.features import add_forecast, build_blocks, training_rows
from task_a.model import MODEL_PATH


# Each start is the first day a fitted model is asked to predict. The last
# boundary reserves the final complete month for evaluation after selection.
FOLD_EDGES = pd.to_datetime(["2025-07-01", "2025-10-01", "2026-01-01",
                             "2026-04-01", "2026-06-01"])


def make_model(leaves):
    return lgb.LGBMClassifier(
        objective="binary", num_leaves=leaves, n_estimators=180, learning_rate=0.035,
        min_child_samples=120, reg_lambda=8, colsample_bytree=0.9, verbosity=-1,
        deterministic=True, force_col_wise=True, random_state=24, n_jobs=4,
    )


def baseline(x_train, y_train, x_val):
    """Feeder/block prior, shrunk towards the historical block rate."""
    keys = ["feeder_id", "block"]
    history = x_train[keys].assign(trip=y_train)
    block_rate = history.groupby("block")["trip"].mean()
    table = history.groupby(keys, observed=True)["trip"].agg(["sum", "count"]).reset_index()
    table["prob"] = (table["sum"] + 30 * table["block"].map(block_rate)) / (table["count"] + 30)
    joined = x_val[keys].merge(table[keys + ["prob"]], how="left", on=keys, validate="many_to_one")
    return joined["prob"].fillna(joined["block"].map(block_rate)).to_numpy()


def best_threshold(y, prob):
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def out_of_fold_demand(data, feats, groups=4):
    """Day-ahead Task B forecasts for every training hour, each month predicted by the
    shipped Task B recipe fitted on the other months. In-sample forecasts would be far
    more accurate than the real test-time forecast and would overstate the feature."""
    month = feats["ts_local"].dt.to_period("M")
    months = sorted(month.unique())
    predicted = pd.Series(np.nan, index=feats.index)
    for part in np.array_split(np.arange(len(months)), groups):
        held = month.isin([months[i] for i in part])
        bundle = fit_models(training_frame(feats[~held], data["trips"]))
        predicted[held] = predict_bundle(bundle, feats[held])
        print(f"Out-of-fold demand forecasts for {months[part[0]]}..{months[part[-1]]}", flush=True)
    return predicted


def train(folder, destination):
    data = load_folder(str(folder))
    rows = training_rows(pd.read_csv(folder / "task_a_labels.csv"))
    # No complete seven-day history exists at the beginning of the archive.
    rows = rows.loc[rows["date"] >= rows["date"].min() + pd.Timedelta(days=7)].reset_index(drop=True)
    feats = build_features(data)
    inputs = build_blocks(data, feats, rows)
    inputs = add_forecast(inputs, rows, feats, data["feeders"], out_of_fold_demand(data, feats))
    labels, dates = rows["trip"], rows["date"]
    all_features = list(inputs.columns)
    candidates = {
        "shallow": (7, all_features),
        "compact": (15, all_features),
        "shallow_without_complaints": (7, [f for f in all_features if f != "complaints_24h"]),
    }
    preds = {name: np.full(len(rows), np.nan) for name in ["prior", *candidates]}
    for start, end in zip(FOLD_EDGES[:-1], FOLD_EDGES[1:]):
        past = dates < start
        valid = (dates >= start) & (dates < end)
        preds["prior"][valid] = baseline(inputs[past], labels[past], inputs[valid])
        for name, (leaves, features) in candidates.items():
            model = make_model(leaves).fit(inputs.loc[past, features], labels[past])
            preds[name][valid] = model.predict_proba(inputs.loc[valid, features])[:, 1]
        print(f"Validated {start.date()} to {end.date()} (exclusive), {valid.sum():,} blocks", flush=True)

    selection = (dates >= FOLD_EDGES[0]) & (dates < FOLD_EDGES[-1])
    scores = {}
    for name, predictions in preds.items():
        y, prob = labels[selection], predictions[selection]
        threshold = best_threshold(y, prob)
        scores[name] = (roc_auc_score(y, prob), f1_score(y, prob >= threshold), threshold)
        auc, f1, _ = scores[name]
        print(f"{name:28s} forward CV AUC {auc:.4f}, F1 {f1:.4f}, threshold {threshold:.8f}")
    name = max(candidates, key=lambda key: scores[key][0])
    leaves, features = candidates[name]
    auc, f1, threshold = scores[name]

    past = dates < FOLD_EDGES[-1]
    holdout_model = make_model(leaves).fit(inputs.loc[past, features], labels[past])
    held_prob = holdout_model.predict_proba(inputs.loc[~past, features])[:, 1]
    holdout_auc = roc_auc_score(labels[~past], held_prob)
    holdout_f1 = f1_score(labels[~past], held_prob >= threshold)
    prior = baseline(inputs[past], labels[past], inputs[~past])
    print(f"Held-out June ({(~past).sum():,}): {name} AUC {holdout_auc:.4f}, F1 {holdout_f1:.4f}. "
          f"Prior AUC {roc_auc_score(labels[~past], prior):.4f}, "
          f"F1 {f1_score(labels[~past], prior >= scores['prior'][2]):.4f}", flush=True)

    model = make_model(leaves).fit(inputs[features], labels)
    bundle = dict(model=model.booster_.model_to_string(), features=features, threshold=threshold,
                  candidate=name, cv_auc=auc, cv_f1=f1, holdout_auc=holdout_auc, holdout_f1=holdout_f1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        joblib.dump(bundle, temp_path, compress=3)
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {destination} ({destination.stat().st_size:,} bytes), trained on {len(labels):,} blocks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train"))
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    train(args.data, args.out)
