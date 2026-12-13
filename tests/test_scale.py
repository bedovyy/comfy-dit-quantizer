import unittest

import torch

from ditquant import scale


def qd(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Symmetric int8 round trip with an already broadcastable scale."""
    return (x / s).round().clamp(-127, 127) * s


class ScaleTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.w = torch.randn(64, 128)

    def test_amax_never_clips(self):
        s = scale.amax(self.w, 127.0, dim=1)
        self.assertTrue(torch.all(self.w.abs().amax(1) / s <= 127.0 + 1e-3))

    def test_percentile_not_above_amax(self):
        s = scale.amax(self.w, 127.0, dim=1)
        p = scale.percentile(self.w, 127.0, dim=1)
        self.assertTrue(torch.all(p <= s + 1e-6))

    def test_mse_not_worse_than_amax(self):
        s_amax = scale.amax(self.w, 127.0, dim=1).unsqueeze(-1)
        s_mse = scale.mse(self.w, 127.0, qd, dim=1).unsqueeze(-1)
        e_amax = (self.w - qd(self.w, s_amax)).pow(2).mean()
        e_mse = (self.w - qd(self.w, s_mse)).pow(2).mean()
        self.assertLessEqual(float(e_mse), float(e_amax) + 1e-9)

    def test_resolve_dispatch(self):
        self.assertEqual(scale.resolve(self.w, "amax", 127.0, dim=1).shape, (64,))

    def test_resolve_rejects_unknown(self):
        with self.assertRaises(ValueError):
            scale.resolve(self.w, "median", 127.0)


if __name__ == "__main__":
    unittest.main()
