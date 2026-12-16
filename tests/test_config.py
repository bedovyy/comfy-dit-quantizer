import unittest

from ditquant.config import ConfigError, parse
from ditquant.quant_type import UnsupportedError


class ParseTest(unittest.TestCase):
    def test_minimal(self):
        cfg = parse({"rules": [{"match": [""], "policy": "nvfp4"}]}, "t")
        self.assertEqual(cfg.container, "comfy_quant")
        self.assertEqual(cfg.scale, "amax")
        self.assertEqual(cfg.algorithm, "rtn")
        self.assertEqual(len(cfg.rules), 1)

    def test_metadata_container(self):
        self.assertEqual(parse({"container": "metadata"}, "t").container, "metadata")

    def test_unknown_top_key(self):
        with self.assertRaises(ConfigError) as cm:
            parse({"bogus": 1}, "t")
        self.assertIn("bogus", str(cm.exception))

    def test_unknown_calibration_key(self):
        # A typo in this block used to be read as "unset" and ignored.
        with self.assertRaises(ConfigError) as cm:
            parse({"calibration": {"per-block": 2}}, "t")
        self.assertIn("per-block", str(cm.exception))

    def test_clip_type_is_not_a_calibration_key(self):
        # It was allowed and never read; the type belongs under clip.type.
        with self.assertRaises(ConfigError) as cm:
            parse({"calibration": {"clip_type": "qwen_image"}}, "t")
        self.assertIn("clip_type", str(cm.exception))

    def test_calibration_mode_defaults_to_global(self):
        from ditquant.config import calibration_settings

        cfg = parse({"calibration": {"steps": 4}}, "t")
        self.assertEqual(calibration_settings(cfg)["mode"], "global")
        # None means "auto": all prompts in the resolved prompt file.
        self.assertIsNone(calibration_settings(cfg)["per_block"])

    def test_calibration_mode_is_checked(self):
        with self.assertRaises(ConfigError):
            parse({"calibration": {"mode": "blocks"}}, "t")

    def test_calibration_per_block_must_be_positive(self):
        for bad in (0, -1, True, 1.5, "2"):
            with self.assertRaises(ConfigError):
                parse({"calibration": {"per_block": bad}}, "t")
        # null is "auto": all prompts in the resolved prompt file.
        cfg = parse({"calibration": {"per_block": None}}, "t")
        self.assertIsNone(cfg.calibration["per_block"])
        self.assertEqual(parse({"calibration": {"per_block": 3}}, "t").calibration["per_block"], 3)

    def test_rtn_frozen_is_a_calibration_key(self):
        # pipeline.py reads it and both docs list it; it was missing from the
        # schema, so setting it was an unknown-key error and the branch was dead.
        from ditquant.config import calibration_settings

        cfg = parse({"calibration": {"rtn_frozen": True}}, "t")
        self.assertIs(calibration_settings(cfg)["rtn_frozen"], True)

    def test_calibration_booleans_are_checked(self):
        for key in ("rtn_frozen", "actorder", "carry", "trust", "refit_channel"):
            with self.assertRaises(ConfigError) as cm:
                parse({"calibration": {key: "yes"}}, "t")
            self.assertIn(key, str(cm.exception))

    def test_unknown_policy(self):
        with self.assertRaises(ConfigError) as cm:
            parse({"rules": [{"match": ["a"], "policy": "nvfp5"}]}, "t")
        self.assertIn("nvfp5", str(cm.exception))

    def test_dead_rule(self):
        with self.assertRaises(ConfigError):
            parse({"rules": [{"match": [], "policy": "nvfp4"}]}, "t")

    def test_mxfp8_rejects_mse(self):
        with self.assertRaises(UnsupportedError):
            parse({"rules": [{"match": ["a"], "policy": "mxfp8", "scale": "mse"}]}, "t")

    def test_mxfp8_accepts_gptq(self):
        parse({"rules": [{"match": ["a"], "policy": "mxfp8", "algorithm": "gptq"}]}, "t")

    def test_uniform_w5a8_rejects_gptq(self):
        # 5/6-bit storage has no codebook, so there is no grid to freeze for GPTQ.
        with self.assertRaises(UnsupportedError):
            parse({"rules": [{"match": ["a"], "policy": "w5a8", "algorithm": "gptq"}]}, "t")

    def test_offline_policy_rejected(self):
        with self.assertRaises(UnsupportedError):
            parse({"rules": [{"match": ["a"], "policy": "awq_w4a16"}]}, "t")

    def test_bad_regex(self):
        with self.assertRaises(ConfigError):
            parse({"rules": [{"match": ["("], "regex": True, "policy": "nvfp4"}]}, "t")

    def test_empty_string_matches_everything(self):
        cfg = parse({"rules": [{"match": [""], "policy": "nvfp4"}]}, "t")
        self.assertEqual(cfg.rules[0].match, ("",))


if __name__ == "__main__":
    unittest.main()
