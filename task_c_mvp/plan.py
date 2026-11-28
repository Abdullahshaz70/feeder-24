"""Day-ahead shedding decisions for the FEEDER-24 replay."""
from itertools import product

import numpy as np
import pandas as pd

DEFAULT_MARGIN = 0.0  # Selected by chronological replay in validate.py.
DAY = ["window_id", "date", "grid_station"]
HOUR = DAY + ["hour"]


def pickup_multiplier(streak):
    return 1 + 0.12 * np.minimum(streak, 3)


def plan_station(demand, supply, weights, critical, margin):
    """Choose the least-cost eligible subset per hour, with deterministic rotation."""
    if not 0 <= margin < 1:
        raise ValueError("Safety margin must be in [0, 1)")
    hours, count = demand.shape
    switchable = np.flatnonzero(~critical)
    subsets = np.zeros((2 ** len(switchable), count), dtype=bool)
    subsets[:, switchable] = list(product([False, True], repeat=len(switchable)))
    plan = np.zeros_like(demand, dtype=bool)
    streak = np.zeros(count, dtype=int)
    daily = np.zeros(count, dtype=int)
    for hour in range(hours):
        returning_load = demand[hour] * pickup_multiplier(streak)
        blocked = (streak >= 2) | (daily >= 6)
        choices = subsets[~subsets[:, blocked].any(axis=1)]
        draw = (~choices) @ returning_load
        target = supply[hour] * (1 - margin)
        # If the buffer is unattainable, maximize the remaining headroom.
        excess = np.maximum(draw - target, 0)
        lost = choices @ (demand[hour] * weights)
        # Preserve scarce daily allowances and avoid unnecessary switching on ties.
        index = np.lexsort((choices.sum(axis=1), choices @ daily, lost, excess))[0]
        plan[hour] = choices[index]
        daily += plan[hour]
        streak = np.where(plan[hour], streak + 1, 0)
    return plan


def make_plan(sub_b, station_supply, feeders, *, task_b_rows=None, safety_margin=DEFAULT_MARGIN):
    """Accept keyed forecasts, or pass task_b_rows alongside a two-column submission."""
    keys = ["row_id", "window_id", "date", "hour", "feeder_id"]
    if task_b_rows is not None:
        if (not sub_b.row_id.is_unique or not task_b_rows.row_id.is_unique
                or set(sub_b.row_id) != set(task_b_rows.row_id)):
            raise ValueError("Task B forecast and target row IDs must match exactly")
        sub_b = sub_b[["row_id", "demand_mw"]].merge(task_b_rows[keys], on="row_id", validate="one_to_one")
    elif any(key not in sub_b for key in keys):
        raise ValueError("Pass task_b_rows=... to map submission row IDs to feeders and hours")
    frame = sub_b[keys + ["demand_mw"]].merge(
        feeders[["feeder_id", "grid_station", "critical", "priority_weight"]],
        on="feeder_id", how="left", validate="many_to_one",
    ).merge(station_supply[HOUR + ["available_mw"]], on=HOUR, how="left", validate="many_to_one")
    numbers = frame[["demand_mw", "available_mw", "priority_weight"]]
    if (frame.empty or frame.isna().any().any() or frame.row_id.duplicated().any()
            or frame.duplicated(HOUR + ["feeder_id"]).any()
            or not np.isfinite(numbers).all().all() or (numbers < 0).any().any()
            or not frame.critical.isin([0, 1]).all()):
        raise ValueError("Incomplete, duplicate, or invalid Task C inputs")
    station_counts = feeders.groupby("grid_station").size()
    frame = frame.sort_values(HOUR + ["feeder_id"])
    outputs = []
    for (_, _, station), group in frame.groupby(DAY, sort=False):
        first = group[group.hour == 0]
        count = station_counts[station]
        if (len(first) != count or len(group) != 24 * count
                or not np.array_equal(group.hour, np.repeat(np.arange(24), count))):
            raise ValueError(f"Incomplete 24-hour feeder grid for {station}")
        demand = group.demand_mw.to_numpy().reshape(24, count)
        supply = group.available_mw.to_numpy().reshape(24, count)[:, 0]
        decisions = plan_station(demand, supply, first.priority_weight.to_numpy(),
                                 first.critical.to_numpy(dtype=bool), safety_margin)
        outputs.append(pd.Series(decisions.ravel().astype(int), index=group.row_id))
    decisions = pd.concat(outputs)
    return sub_b[["row_id"]].assign(shed=sub_b.row_id.map(decisions))
