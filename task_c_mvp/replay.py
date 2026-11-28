"""Score one station-day using actual (or explicitly reconstructed) demand."""
from dataclasses import dataclass

import numpy as np

from task_c_mvp.plan import pickup_multiplier


@dataclass
class Replay:
    unserved_cost: float = 0
    critical_penalty: int = 0
    daily_penalty: int = 0
    consecutive_penalty: int = 0
    overload_hours: int = 0

    @property
    def cost(self):
        return self.unserved_cost + self.critical_penalty + self.daily_penalty + self.consecutive_penalty


def replay_station(demand, supply, weights, critical, commands):
    """Rows are consecutive hours of one day, columns are feeders in matching order."""
    demand = np.asarray(demand, dtype=float)
    commands = np.asarray(commands)
    weights = np.asarray(weights, dtype=float)
    critical = np.asarray(critical)
    supply = np.asarray(supply, dtype=float)
    if demand.ndim != 2 or demand.shape != commands.shape:
        raise ValueError("Demand and commands must be matching hour-by-feeder matrices")
    hours, count = demand.shape
    if (supply.shape != (hours,) or weights.shape != (count,) or critical.shape != (count,)
            or not np.isin(commands, [0, 1]).all() or not np.isin(critical, [0, 1]).all()
            or any(not np.isfinite(a).all() or (a < 0).any() for a in (demand, supply, weights))):
        raise ValueError("Invalid station replay inputs")
    critical = critical.astype(bool)
    shed_streak = np.zeros(count, dtype=int)
    outage_streak = np.zeros(count, dtype=int)
    outage_total = np.zeros(count, dtype=int)
    score = Replay()
    for h, command in enumerate(commands.astype(bool)):
        shed = command & ~critical
        score.critical_penalty += 30 * int((command & critical).sum())
        draw = (demand[h] * pickup_multiplier(shed_streak))[~shed].sum()
        overloaded = draw > supply[h] + 1e-9
        score.overload_hours += int(overloaded)
        off = shed | overloaded
        score.unserved_cost += float(demand[h, off] @ weights[off])
        outage_total += off
        outage_streak = np.where(off, outage_streak + 1, 0)
        score.daily_penalty += 15 * int((off & (outage_total > 6)).sum())
        score.consecutive_penalty += 15 * int((outage_streak > 2).sum())
        shed_streak = np.where(shed, shed_streak + 1, 0)
    return score
