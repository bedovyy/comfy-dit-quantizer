import unittest

import torch

from ditquant.metrics import compare


class CompareTest(unittest.TestCase):
    def test_identical(self):
        torch.manual_seed(0)
        w = torch.randn(128, 64)
        m = compare(w, w.clone(), 8.0)
        self.assertEqual(m.cos, 1.0)
        self.assertEqual(m.rel_fro, 0.0)
        self.assertEqual(m.sqnr, float("inf"))

    def test_magnitude_error(self):
        w = torch.ones(64, 32)
        m = compare(w, w * 0.5, 4.0)
        self.assertAlmostEqual(m.rel_fro, 0.5, places=5)
        # cos only sees direction, so a uniform rescale leaves it at 1
        self.assertEqual(m.cos, 1.0)

    def test_direction_error(self):
        w = torch.randn(64, 32)
        m = compare(w, w + torch.randn_like(w), 4.0)
        self.assertLess(m.cos, 1.0)
        self.assertGreater(m.rel_fro, 0.0)

    def test_bits_passthrough(self):
        w = torch.randn(16, 8)
        self.assertEqual(compare(w, w, 4.5).bits, 4.5)

    def test_chunked_input(self):
        w = torch.randn(5000, 4)
        m = compare(w, w + 0.1, 8.0)
        self.assertGreater(m.rel_fro, 0.0)
        self.assertLess(m.cos, 1.0)


if __name__ == "__main__":
    unittest.main()
