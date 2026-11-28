"""Regression checks for dispatch, row alignment and the competition replay."""
import unittest

import numpy as np
import pandas as pd

from task_c_mvp.plan import make_plan, plan_station
from task_c_mvp.replay import replay_station


class ReplayTests(unittest.TestCase):
    def test_ignored_critical_order_and_station_trip(self):
        score = replay_station([[5, 2]], [4], [10, 1], [1, 0], [[1, 1]])
        self.assertEqual(score.critical_penalty, 30)
        self.assertEqual(score.overload_hours, 1)
        self.assertEqual(score.cost, 82)

    def test_pickup_caps_at_three_and_overload_does_not_extend_it(self):
        # Four hours off, then first hour back draws 13.6 MW; next hour draws 10.
        demand = np.full((6, 1), 10.)
        commands = np.array([[1], [1], [1], [1], [0], [0]])
        score = replay_station(demand, [20, 20, 20, 20, 13.59, 10], [1], [0], commands)
        self.assertEqual(score.overload_hours, 1)
        self.assertEqual(score.unserved_cost, 50)
        self.assertEqual(score.consecutive_penalty, 45)
        exact = replay_station(demand, [20, 20, 20, 20, 13.6, 10], [1], [0], commands)
        self.assertEqual(exact.overload_hours, 0)

    def test_seventh_hour_pays_both_penalties(self):
        score = replay_station(np.ones((7, 1)), np.ones(7), [2], [0], np.ones((7, 1)))
        self.assertEqual(score.cost, 14 + 15 + 5 * 15)


class PlannerTests(unittest.TestCase):
    def test_priority_rotation_and_critical_protection(self):
        demand = np.ones((24, 4))
        decisions = plan_station(demand, np.full(24, 3.), np.array([10, 1, 2, 3]),
                                 np.array([True, False, False, False]), 0)
        np.testing.assert_array_equal(decisions[0], [0, 1, 0, 0])
        self.assertFalse(decisions[:, 0].any())
        self.assertTrue((decisions.sum(axis=0) <= 6).all())
        self.assertFalse((decisions[2:] & decisions[1:-1] & decisions[:-2]).any())

    def test_shuffled_arbitrary_ids_and_independent_days(self):
        frames = []
        for window in [701, 9]:
            for feeder in ["c", "b"]:
                for hour in range(24):
                    frames.append((f"{window}-{feeder}-{hour}", window, "2026-06-01",
                                   hour, feeder, 2.))
        keyed = pd.DataFrame(frames, columns=["row_id", "window_id", "date", "hour",
                                              "feeder_id", "demand_mw"])
        feeders = pd.DataFrame({"feeder_id": ["c", "b"], "critical": [1, 0],
                                "grid_station": ["G", "G"], "priority_weight": [10, 1]})
        supply = keyed[keyed.feeder_id.eq("c")][["window_id", "date", "hour"]].copy()
        supply["grid_station"] = "G"
        supply["available_mw"] = np.where(supply.hour == 1, 2., 6.)
        shuffled = keyed.sample(frac=1, random_state=2)
        result = make_plan(shuffled, supply, feeders)
        self.assertEqual(result.row_id.tolist(), shuffled.row_id.tolist())
        self.assertEqual(set(result.loc[result.shed.eq(1), "row_id"]), {"701-b-1", "9-b-1"})
        with self.assertRaises(ValueError):
            make_plan(shuffled.iloc[1:], supply, feeders)


if __name__ == "__main__":
    unittest.main()
