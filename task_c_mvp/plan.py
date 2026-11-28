"""Day-ahead shedding decisions for the FEEDER-24 replay."""
from itertools import product

import numpy as np
import pandas as pd

# Selected by chronological replay (pre-June forecaster, real June demand):
# hard caps x margins 0-15% vs soft caps x margins 0-15%, chosen on June 1-15,
# reported on June 17-29. Soft caps + 7.5% cost 83,800 vs 194,320 for the earlier
# default (hard caps, 0%) and 547,016 for shedding nothing.
DEFAULT_MARGIN = 0.075
DEFAULT_SOFT_CAPS = True  # rules 5/6 are charges of 15/hour in the brief, not bans
DAY = ["window_id", "date", "grid_station"]
HOUR = DAY + ["hour"]


def pickup_multiplier(streak):
    return 1 + 0.12 * np.minimum(streak, 3)


def excess_mw(draw, limit):
    """Ignore only roundoff from summing MW values at the capacity boundary."""
    gap = draw - limit
    return np.where(gap > 8 * np.spacing(np.maximum(draw, limit)), gap, 0.0)


def station_inputs(demand, supply, weights, critical):
    demand, supply, weights = (np.asarray(a, dtype=float) for a in (demand, supply, weights))
    critical = np.asarray(critical)
    if demand.ndim != 2 or not 1 <= demand.shape[0] <= 24 or not demand.shape[1]:
        raise ValueError("Expected up to 24 consecutive hours and at least one feeder")
    hours, count = demand.shape
    if (supply.shape != (hours,) or weights.shape != (count,) or critical.shape != (count,)
            or not np.isin(critical, [0, 1]).all()
            or any(not np.isfinite(a).all() or (a < 0).any() for a in (demand, supply, weights))):
        raise ValueError("Invalid station demand, capacity, priority or critical flag")
    return demand, supply, weights, critical.astype(bool)


def plan_station(demand, supply, weights, critical, margin, soft_caps=False):
    """Choose the least-cost eligible subset per hour, with deterministic rotation.

    soft_caps=False: the 2-consecutive / 6-daily limits are hard bans (original).
    soft_caps=True:  they are what the brief says, a charge of 15 per extra hour
                     (rules 5 and 6). A feeder may then exceed a limit when that
                     is cheaper than the alternative, typically an overload that
                     switches off the whole station.
    """
    if not 0 <= margin < 1:
        raise ValueError("Safety margin must be in [0, 1)")
    demand, supply, weights, critical = station_inputs(demand, supply, weights, critical)
    hours, count = demand.shape
    switchable = np.flatnonzero(~critical)
    # The supplied topology needs at most 256 subsets. Bound memory for larger stations.
    subsets = None
    if len(switchable) <= 12:
        subsets = np.zeros((2 ** len(switchable), count), dtype=bool)
        subsets[:, switchable] = list(product([False, True], repeat=len(switchable)))
    plan = np.zeros_like(demand, dtype=bool)
    streak = np.zeros(count, dtype=int)
    daily = np.zeros(count, dtype=int)
    for hour in range(hours):
        returning_load = demand[hour] * pickup_multiplier(streak)
        blocked = (streak >= 2) | (daily >= 6)
        # Rule 5/6 charge for shedding this feeder this hour (used when soft_caps).
        penalty = 15.0 * (streak >= 2) + 15.0 * (daily >= 6) if soft_caps else np.zeros(count)
        if soft_caps:
            blocked = np.zeros(count, dtype=bool)
        if subsets is None:
            # Consider prefixes in weighted-cost-per-MW order for a large station.
            eligible = np.flatnonzero(~(blocked | critical) & (returning_load > 0))
            ratio = (weights[eligible] * demand[hour, eligible] + penalty[eligible]) / returning_load[eligible]
            ordered = eligible[np.lexsort((eligible, daily[eligible], ratio))]
            choices = np.zeros((len(ordered) + 1, count), dtype=bool)
            for i, feeder in enumerate(ordered, 1):
                choices[i:, feeder] = True
        else:
            choices = subsets[~subsets[:, blocked].any(axis=1)]
        draw = (~choices) @ returning_load
        # With no supply and positive protected demand, switching another line
        # off cannot serve any load. Preserve its outage allowance for later.
        if supply[hour] == 0 and returning_load[critical].sum() > 0:
            streak.fill(0)
            continue
        target = supply[hour] * (1 - margin)
        # If the buffer is unattainable, maximize the remaining headroom.
        excess = excess_mw(draw, target)
        lost = choices @ (demand[hour] * weights + penalty)
        # Preserve scarce daily allowances and avoid unnecessary switching on ties.
        index = np.lexsort((choices.sum(axis=1), choices @ daily, lost, excess))[0]
        plan[hour] = choices[index]
        daily += plan[hour]
        streak = np.where(plan[hour], streak + 1, 0)
    return plan


def make_plan(sub_b, station_supply, feeders, *, task_b_rows=None, safety_margin=DEFAULT_MARGIN,
              soft_caps=DEFAULT_SOFT_CAPS):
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
    supplied = pd.MultiIndex.from_frame(station_supply[HOUR])
    requested = pd.MultiIndex.from_frame(frame[HOUR].drop_duplicates())
    if not supplied.difference(requested).empty:
        raise ValueError("Station supply includes hours with no matching feeder forecasts")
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
                                 first.critical.to_numpy(dtype=bool), safety_margin, soft_caps)
        outputs.append(pd.Series(decisions.ravel().astype(int), index=group.row_id))
    decisions = pd.concat(outputs)
    return sub_b[["row_id"]].assign(shed=sub_b.row_id.map(decisions))
