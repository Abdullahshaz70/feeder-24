"""Expected outage cost using station forecast errors from historical backtests."""
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import ndtr

MODEL_PATH = Path(__file__).with_name("models") / "station_risk.npz"


def calibrate(errors):
    """errors has dimensions day, hour, feeder. Preserve cross-feeder correlation."""
    means, covariances = [], []
    for h in range(24):
        sample = errors[:, max(0, h-1):min(24, h+2)].reshape(-1, errors.shape[-1])
        means.append(sample.mean(axis=0))
        centered = sample - means[-1]
        covariances.append(centered.T @ centered / len(sample))
    return np.array(means), np.array(covariances)


def plan_risk(demand, supply, weights, critical, means, covariances):
    from task_c_mvp.plan import pickup_multiplier

    switchable = np.flatnonzero(~critical)
    choices = np.zeros((2 ** len(switchable), len(weights)), dtype=bool)
    choices[:, switchable] = list(product([False, True], repeat=len(switchable)))
    on = (~choices).astype(float)
    daily = np.zeros(len(weights))
    streak = np.zeros(len(weights))
    plan = np.zeros_like(demand, dtype=bool)
    for hour, forecast in enumerate(demand):
        draws = on * pickup_multiplier(streak)
        # Half the measured bias is retained to reduce sensitivity to seasonal drift.
        center = draws @ (forecast + 0.5 * means[hour])
        variance = ((draws @ covariances[hour]) * draws).sum(axis=1)
        overload = ndtr((center - supply[hour]) / np.sqrt(np.maximum(variance, 0.2**2)))
        price = forecast * weights + 15 * (daily >= 6) + 15 * (streak >= 2)
        expected_cost = choices @ price + overload * (on @ price)
        plan[hour] = choices[np.argmin(expected_cost)]
        daily += plan[hour]
        streak = (streak + 1) * plan[hour]
    return plan
