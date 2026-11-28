import unittest

import numpy as np

from task_c_mvp.risk import calibrate, plan_risk


class RiskTests(unittest.TestCase):
    def test_correlated_errors_increase_overload_risk(self):
        # Same marginal errors. When errors cancel, both lines can stay on.
        sample = np.ones((4, 24, 2))
        sample[:2] *= -1
        demand = np.full((1, 2), 2.0)
        inputs = demand, np.array([4.3]), np.array([10., 1.]), np.array([True, False])
        self.assertEqual(plan_risk(*inputs, *calibrate(sample)).tolist(), [[False, True]])
        sample[:, :, 1] *= -1
        self.assertEqual(plan_risk(*inputs, *calibrate(sample)).tolist(), [[False, False]])
