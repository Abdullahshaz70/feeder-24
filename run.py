"""Generate all three FEEDER-24 submissions from one input folder."""
import argparse
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from core.demand import MODEL_PATH, predict_demand
from core.features import build_features
from core.load import load_folder
from task_a.model import predict_trip
from task_c_mvp.plan import make_plan


def validate_targets(risk, demand):
    keys = ["window_id", "date", "feeder_id"]
    for frame, period, length in ((risk, "block", 4), (demand, "hour", 24)):
        columns = keys + [period]
        if (frame.empty or frame[columns + ["row_id"]].isna().any().any()
                or not frame.row_id.is_unique or frame.duplicated(columns).any()
                or not frame[period].isin(range(length)).all()
                or not frame.groupby(keys).size().eq(length).all()):
            raise ValueError(f"Incomplete or duplicate target rows for {period}")
    a = pd.MultiIndex.from_frame(risk[keys].drop_duplicates())
    b = pd.MultiIndex.from_frame(demand[keys].drop_duplicates())
    if not a.symmetric_difference(b).empty:
        raise ValueError("A and B target different feeder-days")


def generate_submissions(folder):
    """Return A, B, C DataFrames in input row order for both CLI and UI callers."""
    folder = Path(folder)
    for name in ("task_a_rows", "task_b_rows", "station_supply", "meter_readings",
                 "trip_log", "shedding_log", "weather"):
        if not (folder / f"{name}.csv").is_file():
            raise FileNotFoundError(folder / f"{name}.csv")
    for name in ("feeders.csv", "calendar.csv"):
        if not any((root / name).is_file() for root in (folder, folder.parent)):
            raise FileNotFoundError(folder / name)
    data = load_folder(str(folder))
    validate_targets(data["task_a_rows"], data["task_b_rows"])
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


@contextmanager
def export_lock(directory):
    """Serialize writers. The OS releases the lock even if a process exits."""
    with (directory / ".feeder24-export.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # closing the handle releases the lock


def write_submissions(results, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staging:
        staged = []
        for name, result in zip("abc", results, strict=True):
            path = Path(staging) / f"submission_{name}.csv"
            result.to_csv(path, index=False)
            staged.append(path)
        with export_lock(directory):
            backups = {}
            published = []
            for path in staged:
                dest = directory / path.name
                if dest.exists():
                    backup = path.with_suffix(".bak")
                    shutil.copyfile(dest, backup)
                    backups[dest] = backup
            try:
                for path in staged:
                    dest = directory / path.name
                    path.replace(dest)
                    published.append(dest)
            except OSError:
                for dest in reversed(published):
                    if dest in backups:
                        backups[dest].replace(dest)
                    else:
                        dest.unlink()
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    results = generate_submissions(args.input)
    write_submissions(results, args.out)
    print(f"Wrote A/B/C rows {[len(result) for result in results]} in {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()
