import unittest

import torch

from ditquant.ptq.hessian import pack, unpack


class PackTest(unittest.TestCase):
    def test_roundtrip_exact_for_symmetric(self):
        torch.manual_seed(0)
        for k in (1, 2, 3, 7, 16, 33):
            a = torch.randn(k, k)
            H = a + a.t()  # exactly symmetric
            v = pack(H)
            self.assertEqual(v.numel(), k * (k + 1) // 2)
            self.assertTrue(torch.equal(unpack(v), H), f"k={k}")

    def test_roundtrip_close_for_covariance(self):
        # BLAS covariances are symmetric only to float noise; the mirror step
        # keeps the lower half and reuses it for the upper half.
        torch.manual_seed(0)
        for k in (7, 33):
            a = torch.randn(64, k)
            H = a.t() @ a
            self.assertTrue(torch.allclose(unpack(pack(H)), H, atol=1e-6))

    def test_size_is_half(self):
        self.assertEqual(pack(torch.eye(64)).numel() * 2, 64 * 65)

    def test_fp16_roundtrip(self):
        torch.manual_seed(0)
        a = torch.randn(256, 256)
        H = a.t() @ a
        s = H.abs().max()
        back = unpack(pack(H / s).to(torch.float16)).float() * s
        self.assertTrue(torch.allclose(back, H, rtol=2e-3, atol=1e-3))

    def test_rejects_bad_length(self):
        with self.assertRaises(ValueError):
            unpack(torch.zeros(9))  # 9 is not a triangular number


class BundleTest(unittest.TestCase):
    def test_default_bundle_is_fp16(self):
        import tempfile
        from pathlib import Path

        from ditquant.ptq.hessian import load_bundle, save_bundle

        torch.manual_seed(0)
        a = torch.randn(64, 64)
        ref = a.t() @ a
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.safetensors"
            save_bundle(path, {"layer": ref.clone()}, {"layers": ["layer"]})
            self.assertEqual([p.name for p in Path(d).iterdir()], ["b.safetensors"])
            b = load_bundle(path)
            self.assertEqual(b.meta["dtype"], "fp16")
            self.assertEqual(b.meta["layout"], "triangle")
            got = b["layer"]
            self.assertLess(float((got - ref).abs().max() / ref.abs().max()), 5e-3)

    def test_manifest_is_readable_without_torch(self):
        import tempfile
        from pathlib import Path

        from ditquant.ptq.hessian import read_manifest, save_bundle

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.safetensors"
            save_bundle(path, {"a": torch.eye(4)}, {"layers": ["a"], "steps": 8})
            meta = read_manifest(path)
            self.assertEqual(meta["layers"], ["a"])
            self.assertEqual(meta["steps"], 8)
            self.assertEqual(meta["layout"], "triangle")

    def test_a_failed_write_leaves_no_file(self):
        import tempfile
        from pathlib import Path

        from ditquant.ptq.hessian import save_bundle

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.safetensors"
            with self.assertRaises(TypeError):
                save_bundle(path, {"a": torch.eye(4)}, {"layers": [object()]})
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_missing_layer_returns_none(self):
        import tempfile
        from pathlib import Path

        from ditquant.ptq.hessian import load_bundle, save_bundle

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.safetensors"
            save_bundle(path, {"a": torch.eye(4)}, {"layers": ["a"]})
            b = load_bundle(path)
            self.assertIsNone(b.get("b"))
            self.assertIn("a", b)

    def test_a_bundle_can_hold_no_hessians(self):
        import tempfile
        from pathlib import Path

        from ditquant.ptq.hessian import load_bundle, save_bundle

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.safetensors"
            save_bundle(path, {}, {"layers": [], "nonlinear": ["blocks.0.table"]})
            b = load_bundle(path)
            self.assertEqual(len(b), 0)
            self.assertEqual(b.meta["nonlinear"], ["blocks.0.table"])

    def test_overlay_reads_extras_before_the_base(self):
        import tempfile
        from pathlib import Path

        from ditquant.ptq.hessian import Overlay, load_bundle, save_bundle

        with tempfile.TemporaryDirectory() as d:
            base_path = Path(d) / "base.safetensors"
            extra_path = Path(d) / "extras.safetensors"
            save_bundle(base_path, {"a": torch.eye(4), "b": torch.eye(4)}, {"layers": ["a", "b"]})
            save_bundle(extra_path, {"c": torch.eye(4)}, {"layers": ["c"], "extras": "x"})
            base = load_bundle(base_path)
            overlay = Overlay(base, load_bundle(extra_path))
            self.assertEqual(len(overlay), 3)
            self.assertIn("c", overlay)
            self.assertIsNotNone(overlay.get("c"))
            self.assertIsNotNone(overlay.get("a"))
            self.assertIsNone(overlay.get("z"))
            self.assertEqual(overlay.keys(), ["a", "b", "c"])
            self.assertEqual(overlay.meta, base.meta)


if __name__ == "__main__":
    unittest.main()
