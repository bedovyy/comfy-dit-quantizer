"""Latent comparison metrics (no model needed)."""
import math
import unittest

import torch

from tools.compare_latents import metrics


class MetricsTest(unittest.TestCase):
    def test_identity(self):
        a = torch.randn(1, 16, 1, 8, 8)
        m = metrics(a, a.clone())
        self.assertEqual(m["mse"], 0.0)
        self.assertEqual(m["max"], 0.0)
        self.assertAlmostEqual(m["cos"], 1.0, places=5)
        self.assertAlmostEqual(m["var_ratio"], 1.0, places=5)

    def test_known_offset(self):
        a = torch.ones(64)
        b = a + 0.5
        m = metrics(a, b)
        self.assertAlmostEqual(m["mse"], 0.25, places=6)
        self.assertAlmostEqual(m["mae"], 0.5, places=6)
        self.assertAlmostEqual(m["max"], 0.5, places=6)
        self.assertAlmostEqual(m["rel_rmse"], 0.5, places=6)
        self.assertAlmostEqual(m["snr_db"], 10.0 * math.log10(4.0), places=3)

    def test_var_ratio_detects_shrinkage(self):
        a = torch.randn(1024)
        m = metrics(a, a * 0.5)
        self.assertAlmostEqual(m["var_ratio"], 0.25, places=4)
        self.assertAlmostEqual(m["rel_rmse"], 0.5, places=5)

    def test_outlier_pct_is_relative_to_peak(self):
        a = torch.zeros(1000)
        a[0] = 10.0
        b = a.clone()
        b[1] = 1.0  # 10% of the peak -> counted as an outlier
        m = metrics(a, b)
        self.assertAlmostEqual(m["outlier_pct"], 0.1, places=6)


if __name__ == "__main__":
    unittest.main()
