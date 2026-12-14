"""Group splitting for calibration (no model needed)."""
import tempfile
import unittest

from ditquant.ptq.calibration import _estimate_bytes, _passes, _split


class EstimateTest(unittest.TestCase):
    def test_fp16_triangle_is_k_squared(self):
        self.assertEqual(_estimate_bytes({"a": (1, 8), "b": (1, 4)}), 64 + 16)

    def test_empty(self):
        self.assertEqual(_estimate_bytes({}), 0)


class SplitTest(unittest.TestCase):
    def test_keeps_every_layer(self):
        shapes = {"a": (1, 8192), "b": (1, 8192), "c": (1, 2048), "d": (1, 1024), "e": (1, 256)}
        groups = _split(shapes, 2)
        self.assertEqual(sum(len(g) for g in groups), 5)
        self.assertEqual(sorted(n for g in groups for n in g), sorted(shapes))

    def test_balances_by_k_squared(self):
        shapes = {"a": (1, 8192), "b": (1, 8192), "c": (1, 2048), "d": (1, 2048)}
        groups = _split(shapes, 2)
        weight = [sum(k[-1] * k[-1] for k in g.values()) for g in groups]
        self.assertLessEqual(max(weight) / min(weight), 1.05)

    def test_never_returns_empty_group(self):
        groups = _split({"a": (1, 64)}, 4)
        self.assertEqual(len(groups), 1)


class PassesTest(unittest.TestCase):
    def test_requested_count_is_honoured(self):
        logs: list[str] = []
        with tempfile.NamedTemporaryFile() as f:
            groups = _passes({"a": (1, 4096), "b": (1, 2048), "c": (1, 2048)}, f.name, 2, logs.append)
        self.assertEqual(len(groups), 2)
        self.assertEqual(sum(len(g) for g in groups), 3)
        self.assertTrue(logs and "2 passes" in logs[0])

    def test_one_pass_when_not_requested(self):
        with tempfile.NamedTemporaryFile() as f:
            groups = _passes({"a": (1, 64)}, f.name, None, lambda m: None)
        self.assertEqual(groups, [{"a": (1, 64)}])


if __name__ == "__main__":
    unittest.main()
