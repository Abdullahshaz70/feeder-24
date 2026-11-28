"""Integration stress tests using the local organizer dataset and packaged models."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from run import generate_submissions, write_submissions
from task_c_mvp.plan import make_plan


DATA = Path(__file__).resolve().parents[1] / "data"
TEST = DATA / "test"


@unittest.skipUnless((TEST / "task_b_rows.csv").exists(), "Requires the organizer dataset")
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = {p.stem: pd.read_csv(p) for p in TEST.glob("*.csv")
                      if not p.name.startswith("sample_")}
        cls.results = generate_submissions(TEST)

    def test_exports_match_templates_and_outage_limits(self):
        with TemporaryDirectory() as out:
            write_submissions(self.results, out)
            for task in "abc":
                actual = pd.read_csv(Path(out) / f"submission_{task}.csv")
                template = pd.read_csv(TEST / f"sample_submission_{task}.csv")
                self.assertEqual(actual.columns.tolist(), template.columns.tolist())
                self.assertTrue(actual.row_id.equals(template.row_id))
                self.assertTrue(np.isfinite(actual).all().all())
        plan = self.inputs["task_b_rows"].merge(self.results[2], on="row_id")
        plan = plan.merge(pd.read_csv(DATA / "feeders.csv"), on="feeder_id")
        self.assertFalse(plan.loc[plan.critical.eq(1), "shed"].any())
        self.assertTrue(plan.shed.isin([0, 1]).all())
        # The shipped plan uses soft caps (rules 5/6 are 15/hour charges, see plan.py),
        # so it may exceed 6 h/day or 2 h in a row when that is cheaper. The hard-cap
        # mode must still never exceed them.
        hard = make_plan(self.results[1], self.inputs["station_supply"], pd.read_csv(DATA / "feeders.csv"),
                         task_b_rows=self.inputs["task_b_rows"], soft_caps=False)
        hard = self.inputs["task_b_rows"].merge(hard, on="row_id")
        for _, group in hard.sort_values("hour").groupby(["window_id", "date", "feeder_id"]):
            self.assertLessEqual(group.shed.sum(), 6)
            self.assertFalse(group.shed.rolling(3).sum().eq(3).any())

    def test_every_window_in_isolation_with_new_ids_and_shuffled_rows(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("feeders.csv", "calendar.csv"):
                (folder / name).write_bytes((DATA / name).read_bytes())
            for window in self.inputs["task_b_rows"].window_id.unique():
                for name, table in self.inputs.items():
                    part = table.loc[table.window_id.eq(window)].sample(frac=1, random_state=21).copy()
                    part.window_id += 900
                    if "row_id" in part:
                        part.row_id += 900000
                    part.to_csv(folder / f"{name}.csv", index=False)
                for batch, fresh in zip(self.results, generate_submissions(folder)):
                    expected = batch.set_index("row_id").loc[fresh.row_id - 900000]
                    pd.testing.assert_frame_equal(expected.reset_index(drop=True),
                                                  fresh.drop(columns="row_id").reset_index(drop=True),
                                                  rtol=1e-10, atol=1e-12)

    def test_three_hundred_windows(self):
        def repeat_windows(table):
            copies = []
            for offset in range(20):
                part = table.copy()
                part.window_id += 100 * offset
                if "row_id" in part:
                    part.row_id += 20000 * offset
                copies.append(part)
            return pd.concat(copies, ignore_index=True).sample(frac=1, random_state=76)
        forecast = self.inputs["task_b_rows"].merge(self.results[1], on="row_id")
        keyed = repeat_windows(forecast)
        result = make_plan(keyed, repeat_windows(self.inputs["station_supply"]),
                           pd.read_csv(DATA / "feeders.csv"))
        self.assertTrue(result.row_id.equals(keyed.row_id))
        expected = self.results[2].set_index("row_id").shed.reindex(result.row_id % 20000)
        np.testing.assert_array_equal(result.shed, expected)
