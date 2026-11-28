"""Deterministic QA for Task C and the submission runner."""
from itertools import product
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from run import export_lock, validate_targets, write_submissions
from task_c_mvp.plan import make_plan, plan_station
from task_c_mvp.replay import replay_station


def scalar_replay(demand, supply, weights, critical, commands):
    """Independent rule-by-rule implementation, including ignored critical orders."""
    counts = [0] * len(weights)
    outages = counts.copy()
    scheduled = counts.copy()
    loss = critical_fines = daily_fines = streak_fines = trips = 0
    for loads, limit, orders in zip(demand, supply, commands):
        off = [bool(order and not protected) for order, protected in zip(orders, critical)]
        draw = sum(mw * (100 + 12 * min(k, 3)) / 100
                   for mw, k, cut in zip(loads, scheduled, off) if not cut)
        tripped = draw > limit + 1e-12
        trips += int(tripped)
        for i, cut in enumerate(off):
            critical_fines += 30 * int(orders[i] and critical[i])
            scheduled[i] = scheduled[i] + 1 if cut else 0
            if cut or tripped:
                loss += loads[i] * weights[i]
                counts[i] += 1
                outages[i] += 1
                daily_fines += 15 * int(counts[i] > 6)
                streak_fines += 15 * int(outages[i] > 2)
            else:
                outages[i] = 0
    return loss, critical_fines, daily_fines, streak_fines, trips


class StressTests(unittest.TestCase):
    def test_random_scores_match_scalar_oracle(self):
        rng = np.random.default_rng(207)
        for case in range(500):
            n = int(rng.integers(1, 11))
            d = rng.integers(0, 15, (24, n)).astype(float)
            s = rng.uniform(0, 14 * n, 24)
            w = rng.integers(1, 11, n)
            c = rng.integers(0, 2, n)
            commands = rng.integers(0, 2, (24, n))
            result = replay_station(d, s, w, c, commands)
            with self.subTest(case=case):
                self.assertEqual((result.unserved_cost, result.critical_penalty, result.daily_penalty,
                                  result.consecutive_penalty, result.overload_hours),
                                 scalar_replay(d, s, w, c, commands))

    def test_random_plans_match_independent_hourly_search(self):
        rng = np.random.default_rng(821)
        for _ in range(120):
            n = int(rng.integers(1, 7))
            demand = rng.integers(0, 11, (24, n))
            weights = rng.integers(1, 7, n)
            critical = rng.integers(0, 2, n)
            supply = rng.uniform(0, 10 * n, 24)
            margin = rng.choice([0., .05, .12])
            plan = plan_station(demand, supply, weights, critical, margin)
            total = np.zeros(n, dtype=int)
            streak = total.copy()
            for h, selected in enumerate(plan):
                eligible = np.flatnonzero((critical == 0) & (total < 6) & (streak < 2))
                self.assertTrue(set(np.flatnonzero(selected)).issubset(eligible))
                returning = demand[h] * (1 + .12 * np.minimum(streak, 3))
                def score(off):
                    excess = sum(returning[i] for i in range(n) if i not in off) - supply[h] * (1-margin)
                    return max(0., round(excess, 10)), sum(weights[i]*demand[h,i] for i in off)
                all_choices = (set(i for i,b in zip(eligible, mask) if b)
                               for mask in product((0, 1), repeat=len(eligible)))
                self.assertEqual(score(set(np.flatnonzero(selected))), min(map(score, all_choices)))
                total += selected
                streak = (streak + 1) * selected

    def test_equal_supply_decimal_and_small_real_excess(self):
        np.testing.assert_array_equal(plan_station([[.1, .2]], [.3], [1, 1], [0, 0], 0), [[0, 0]])
        self.assertTrue(plan_station([[.1, .2]], [.3 - 1e-10], [1, 1], [0, 0], 0).any())
        self.assertEqual(replay_station([[.1, .2]], [.3-1e-10], [1, 1], [0, 0], [[0,0]]).overload_hours, 1)

    def test_large_station_and_critical_protection(self):
        protected = np.zeros(40, dtype=int)
        protected[:5] = 1
        p = plan_station(np.ones((24,40)), np.full(24,32.), np.ones(40), protected, 0)
        self.assertEqual(p[0].sum(), 8)
        self.assertFalse(p[:, :5].any())
        self.assertTrue((p.sum(axis=0) <= 6).all())
        self.assertFalse((p[:-2] & p[1:-1] & p[2:]).any())

    def test_zero_supply_does_not_create_next_hour_pickup(self):
        args = ([[10., 2.], [10., 2.]], [0., 12.], [10., 1.], [1, 0])
        plan = plan_station(*args, 0)
        self.assertFalse(plan.any())
        self.assertEqual(replay_station(*args, plan).cost, 102)

    def test_bad_station_values(self):
        for val in [-1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                plan_station([[1, val]], [1], [1,1], [0,1], 0)
        with self.assertRaises(ValueError):
            plan_station([[1, 1]], [1], [1,1], [0,2], 0)

    def test_absent_station_and_missing_blocks(self):
        rows = pd.DataFrame(dict(row_id=range(24), feeder_id="F", date="D", hour=range(24),
                                 window_id=9, demand_mw=1))
        meta = pd.DataFrame(dict(feeder_id=["F","Q"], grid_station=["G","H"],
                                 critical=[1,0], priority_weight=[10,1]))
        supply = rows[["window_id","date","hour"]].assign(available_mw=2)
        with self.assertRaises(ValueError):
            make_plan(rows, pd.concat([supply.assign(grid_station=g) for g in ["G","H"]]), meta)
        blocks = rows.iloc[:4].assign(block=range(4))
        validate_targets(blocks, rows)
        with self.assertRaises(ValueError):
            validate_targets(blocks.iloc[:3], rows)

    def test_export_failure_and_retry(self):
        with TemporaryDirectory() as root:
            out = Path(root)
            results = [pd.DataFrame({"x":[i]}) for i in range(3)]
            write_submissions(results, out)
            before = {p:p.read_bytes() for p in out.glob("*.csv")}
            next_run = [frame + 5 for frame in results]
            replace = Path.replace
            def inject(path, target):
                if path.name == "submission_b.csv":
                    raise PermissionError("CSV locked")
                return replace(path, target)
            with patch.object(Path, "replace", inject), self.assertRaises(PermissionError):
                write_submissions(next_run, out)
            self.assertEqual(before, {p:p.read_bytes() for p in out.glob("*.csv")})
            if os.name == "nt":
                with (out/"submission_b.csv").open("rb"), self.assertRaises(PermissionError):
                    write_submissions(next_run, out)
                self.assertEqual(before, {p:p.read_bytes() for p in out.glob("*.csv")})
            with export_lock(out), self.assertRaises(OSError):
                write_submissions(next_run, out)
            write_submissions(next_run, out)
            self.assertEqual(pd.read_csv(out/"submission_b.csv").x.tolist(), [6])
