"""Day-ahead shedding decisions for the FEEDER-24 replay."""
from itertools import product

import numpy as np
import pandas as pd
from task_c_mvp import risk

# Selected by chronological replay (pre-June forecaster, real June demand), choosing
# on June 1-15 and reporting June 17-29 (task_c_mvp/validate_softcaps.py and
# task_c_mvp/validate_beam.py):
#   hard caps, 0%        180,565      shed nothing     547,016
#   greedy soft, 7.5%     81,105      beam soft, 7.5%   78,251  <- shipped
DEFAULT_MARGIN = 0.075
DEFAULT_SOFT_CAPS = True  # rules 5/6 are charges of 15/hour in the brief, not bans
DEFAULT_PLANNER = "beam"  # The calibrated risk alternative regressed in the April replay.
BEAM_WIDTH = 16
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


def plan_beam(demand, supply, weights, critical, margin, width=BEAM_WIDTH, excess_weight=1.0):
    """Whole-day beam search over feeder subsets (soft caps by construction).

    Hour cost mirrors the replay: shedding costs demand*weight, plus 15 for each
    rule-5/6 breach; a predicted overload (draw incl. pick-up > supply*(1-margin))
    costs the whole station and runs every feeder's outage clock. The `width`
    cheapest partial day-plans are kept after every hour, so a choice now is judged
    by what it does to later hours (pick-up surges, used-up allowances).
    Stations with more than 12 switchable feeders fall back to the greedy planner.
    """
    demand, supply, weights, critical = station_inputs(demand, supply, weights, critical)
    if not 0 <= margin < 1:
        raise ValueError("Safety margin must be in [0, 1)")
    H, n = demand.shape
    sw = np.flatnonzero(~critical)
    if len(sw) > 12:
        return plan_station(demand, supply, weights, critical, margin, soft_caps=True)
    subs = np.zeros((2 ** len(sw), n), dtype=bool)
    subs[:, sw] = list(product([False, True], repeat=len(sw)))
    # beam item: (cost, shed_streak, outage_streak, outage_total, plan)
    beam = [(0.0, np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros((H, n), bool))]
    for h in range(H):
        target = supply[h] * (1 - margin)
        full = float(demand[h] @ weights)
        cand = {}
        for cost, sstreak, ostreak, ototal, plan in beam:
            load = demand[h] * pickup_multiplier(sstreak)
            draw = (~subs) @ load
            over = draw > target + 1e-9
            off = np.where(over[:, None], True, subs)               # overload -> everyone off
            new_total = ototal + off
            new_ostreak = np.where(off, ostreak + 1, 0)
            pen = 15 * ((off & (new_total > 6)).sum(1) + (new_ostreak > 2).sum(1))
            # A predicted overload costs the whole station, plus a share for how far
            # above target it is, so the planner still cuts as much excess as it can
            # when the margin target is unreachable (the real supply may still hold).
            excess = np.maximum(draw - target, 0.0) / max(supply[h], 1e-6)
            lost = np.where(over, full * (1 + excess_weight * excess), subs @ (demand[h] * weights))
            total = cost + lost + pen
            for i in np.argsort(total, kind="stable")[:width]:
                key = (subs[i].tobytes(), sstreak.tobytes(), ostreak.tobytes(), ototal.tobytes())
                if key in cand and cand[key][0] <= total[i]:
                    continue
                p = plan.copy()
                p[h] = subs[i]
                cand[key] = (float(total[i]), np.where(subs[i], sstreak + 1, 0), new_ostreak[i], new_total[i], p)
        beam = sorted(cand.values(), key=lambda t: t[0])[:width]
    return beam[0][4]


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
              soft_caps=DEFAULT_SOFT_CAPS, planner=DEFAULT_PLANNER):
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
    calibration = {}
    if planner == "risk" and soft_caps and safety_margin == DEFAULT_MARGIN:
        with np.load(risk.MODEL_PATH, allow_pickle=False) as archive:
            calibration = dict(archive)
    outputs = []
    for (_, _, station), group in frame.groupby(DAY, sort=False):
        first = group[group.hour == 0]
        count = station_counts[station]
        if (len(first) != count or len(group) != 24 * count
                or not np.array_equal(group.hour, np.repeat(np.arange(24), count))):
            raise ValueError(f"Incomplete 24-hour feeder grid for {station}")
        demand = group.demand_mw.to_numpy().reshape(24, count)
        supply = group.available_mw.to_numpy().reshape(24, count)[:, 0]
        weights, critical = first.priority_weight.to_numpy(), first.critical.to_numpy(dtype=bool)
        ids = calibration.get(f"{station}_ids")
        if (ids is not None and np.array_equal(ids, first.feeder_id.to_numpy())
                and (~critical).sum() <= 12):
            decisions = risk.plan_risk(demand, supply, weights, critical,
                                       calibration[f"{station}_mean"], calibration[f"{station}_cov"])
        elif planner in ("risk", "beam") and soft_caps:
            decisions = plan_beam(demand, supply, weights, critical, safety_margin)
        else:  # greedy hour-by-hour; the only mode that supports hard caps
            decisions = plan_station(demand, supply, weights, critical, safety_margin, soft_caps)
        outputs.append(pd.Series(decisions.ravel().astype(int), index=group.row_id))
    decisions = pd.concat(outputs)
    return sub_b[["row_id"]].assign(shed=sub_b.row_id.map(decisions))
