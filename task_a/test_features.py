"""Regression checks for midnight cutoffs and isolation between test windows."""
import unittest

import pandas as pd

from task_a.features import _meter_history, _trip_history, add_forecast, target_hours, training_rows


class ForecastCutoffTests(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2026-06-10")
        self.rows = pd.DataFrame(dict(window_id=[8, 3], feeder_id=["F01"] * 2,
                                      date=[self.day] * 2, block=[3, 3]))

    def test_trip_interval_is_seven_days_ending_at_midnight(self):
        trips = pd.DataFrame({
            "window_id": [8] * 5 + [3],
            "feeder_id": ["F01"] * 6,
            "trip_time": ["2026-06-02 23:59", "2026-06-03 00:00", "2026-06-09 23:59",
                          "2026-06-09 23:59", "2026-06-10 00:00", "2026-06-10 05:00"],
        })
        history = _trip_history(self.rows, trips)
        self.assertEqual(history.trips_7d.tolist(), [2, 0])
        self.assertEqual(history.trips_same_block_7d.tolist(), [1, 0])
        self.assertEqual(history.trips_24h.tolist(), [1, 0])
        self.assertAlmostEqual(history.hours_since_trip[0], 1 / 60)
        self.assertEqual(history.hours_since_trip[1], 168)

    def test_meter_window_ignores_old_and_target_day_observations(self):
        meter = pd.DataFrame({
            "window_id": [8, 8, 8, 8, 3], "feeder_id": ["F01"] * 5,
            "ts_local": pd.to_datetime(["2026-06-02 19:00", "2026-06-03 19:00",
                                        "2026-06-09 19:00", "2026-06-10 19:00", "2026-06-09 19:00"]),
            "load_mw": [99, 2, 4, 99, 6], "voltage_kv": [11] * 5, "offline": [False] * 5,
        })
        data = {"meter": meter, "feeders": pd.DataFrame({"feeder_id": ["F01"], "capacity_mw": [10]})}
        history = _meter_history(self.rows, data)
        self.assertAlmostEqual(history.util_mean_same_block_7d[0], 0.3)
        self.assertEqual(history.util_mean_last_evening.tolist(), [0.4, 0.6])

    def test_complaints_only_use_previous_completed_evening(self):
        labels = pd.DataFrame({
            "feeder_id": ["F01"] * 4, "date": ["2026-06-09", "2026-06-10", "2026-06-10", "2026-06-12"],
            "block": [3, 0, 3, 0], "complaints_24h": [4, 22, 35, 99],
        })
        snapshot = training_rows(labels).complaints_24h
        self.assertEqual(snapshot.iloc[1:3].tolist(), [4, 4])
        self.assertTrue(snapshot.iloc[[0, 3]].isna().all())

    def test_forecast_uses_own_window_target_block_only(self):
        hours = pd.to_datetime(["2026-06-09 19:00", "2026-06-10 18:00", "2026-06-10 23:00",
                                "2026-06-10 19:00"])
        feats = pd.DataFrame({"window_id": [8, 8, 8, 3], "feeder_id": ["F01"] * 4, "ts_local": hours})
        target = target_hours(feats, self.rows)
        self.assertEqual(len(target), 3)  # the history day is dropped
        frame = pd.DataFrame({"util_peak_same_block_7d": [0.5, 0.1]})
        predicted = pd.Series([2.0, 6.0, 9.0], index=target.index)
        out = add_forecast(frame, self.rows, target, pd.DataFrame({"feeder_id": ["F01"], "capacity_mw": [10]}),
                           predicted)
        self.assertAlmostEqual(out.fc_util_mean[0], 0.4)
        self.assertAlmostEqual(out.fc_util_peak[0], 0.6)
        self.assertAlmostEqual(out.fc_util_peak[1], 0.9)
        self.assertAlmostEqual(out.fc_vs_hist[1], 0.8)


if __name__ == "__main__":
    unittest.main()
