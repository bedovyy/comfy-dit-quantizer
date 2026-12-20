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

    def test_the_sampling_defaults_are_the_run_settings(self):
        """A Hessian describes the settings the model is used with."""
        from ditquant.config import calibration_settings

        cal = calibration_settings(parse({}, "t"))
        self.assertEqual(cal["cfg"], 5.0)
        self.assertEqual(cal["steps"], 30)
        self.assertEqual(cal["resolution"], 1024)
        self.assertEqual(cal["sampler"], "euler")
        self.assertEqual(cal["scheduler"], "simple")
        self.assertEqual(
            cal["negative"], "worst quality, blurry, jittery, artifacts, distorted"
        )

    def test_the_sampling_keys_are_checked(self):
        for bad in ({"cfg": "high"}, {"cfg": -1}, {"steps": 0}, {"steps": 8.5},
                    {"resolution": 8}, {"sampler": 3}, {"scheduler": ""},
                    {"negative": ["a"]}):
            with self.assertRaises(ConfigError) as cm:
                parse({"calibration": bad}, "t")
            self.assertIn(next(iter(bad)), str(cm.exception))

    def test_mode_blocks_are_flattened(self):
        """`hessian_dir` belongs to global, `per_block` to sequential."""
        from ditquant.config import calibration_settings

        cfg = parse(
            {"calibration": {
                "mode": "sequential",
                "sequential": {"per_block": 2},
                "global": {"hessian_dir": "/hess"},
            }},
            "t",
        )
        cal = calibration_settings(cfg)
        self.assertEqual(cal["per_block"], 2)
        self.assertEqual(cal["hessian_dir"], "/hess")

    def test_the_flat_spelling_is_still_read(self):
        # Configs written before the mode blocks exist, benchmarks included.
        from ditquant.config import calibration_settings

        cal = calibration_settings(
            parse({"calibration": {"mode": "global", "hessian_dir": "/hess"}}, "t")
        )
        self.assertEqual(cal["hessian_dir"], "/hess")

    def test_a_key_spelled_both_ways_is_refused(self):
        for block, key in (("global", "hessian_dir"), ("sequential", "per_block")):
            with self.assertRaises(ConfigError) as cm:
                parse({"calibration": {block: {key: 4}, key: 4}}, "t")
            self.assertIn("not both", str(cm.exception))

    def test_a_mode_block_takes_only_its_own_key(self):
        with self.assertRaises(ConfigError) as cm:
            parse({"calibration": {"global": {"per_block": 2}}}, "t")
        self.assertIn("per_block", str(cm.exception))
        with self.assertRaises(ConfigError):
            parse({"calibration": {"global": "yes"}}, "t")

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

    def test_uniform_w5a8_accepts_gptq(self):
        # 5/6-bit storage decodes to the uniform integers -L..L; the loop freezes
        # that table (no codebook is stored), so the family is allowed.
        parse({"rules": [{"match": ["a"], "policy": "w5a8_int8", "algorithm": "gptq"}]}, "t")
        parse({"rules": [{"match": ["a"], "policy": "w6a8_int8", "algorithm": "ldlq"}]}, "t")

    def test_offline_policy_rejected(self):
        with self.assertRaises(UnsupportedError):
            parse({"rules": [{"match": ["a"], "policy": "awq_w4a16"}]}, "t")

    def test_bad_regex(self):
        with self.assertRaises(ConfigError):
            parse({"rules": [{"match": ["("], "regex": True, "policy": "nvfp4"}]}, "t")

    def test_empty_string_matches_everything(self):
        cfg = parse({"rules": [{"match": [""], "policy": "nvfp4"}]}, "t")
        self.assertEqual(cfg.rules[0].match, ("",))


class LoadTest(unittest.TestCase):
    def test_a_missing_file_is_a_config_error(self):
        from ditquant.config import load

        with self.assertRaises(ConfigError) as cm:
            load("/nonexistent/preset.yaml")
        self.assertIn("No such file", str(cm.exception))

    def test_broken_yaml_is_a_config_error(self):
        import tempfile
        from pathlib import Path
        from ditquant.config import load

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.yaml"
            p.write_text("rules: [\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load(p)


class OptionValidationTest(unittest.TestCase):
    def test_an_unknown_option_is_a_config_error(self):
        # A typo used to be read as "unset" and silently run the default.
        with self.assertRaises(UnsupportedError) as cm:
            parse({"rules": [{"match": ["a"], "policy": "int8_tensorwise",
                              "options": {"conv_rot": False}}]}, "t")
        self.assertIn("conv_rot", str(cm.exception))

    def test_option_types_are_checked(self):
        for policy, opts in (("int8_tensorwise", {"convrot": "yes"}),
                             ("int8_tensorwise", {"convrot_groupsize": True}),
                             ("asym_w4a8_int8", {"group_size": True})):
            with self.assertRaises(UnsupportedError) as cm:
                parse({"rules": [{"match": ["a"], "policy": policy, "options": opts}]}, "t")
            self.assertIn(next(iter(opts)), str(cm.exception))

    def test_the_symmetric_option_keeps_its_own_message(self):
        with self.assertRaises(UnsupportedError) as cm:
            parse({"rules": [{"match": ["a"], "policy": "asym_w4a8_int8",
                              "options": {"symmetric": False}}]}, "t")
        self.assertIn("symmetric", str(cm.exception))


class CalibrationBlockValidationTest(unittest.TestCase):
    def test_clip_and_vae_keys_are_checked(self):
        for cal in ({"clip": {"path": "c.safetensors", "tpye": "qwen_image"}},
                    {"clip": {"type": "qwen_image"}},
                    {"clip": {"path": "c.safetensors", "type": 3}},
                    {"vae": {"path": 4}},
                    {"vae": {"file": "v.safetensors"}}):
            with self.assertRaises(ConfigError):
                parse({"calibration": cal}, "t")

    def test_folders_are_checked(self):
        parse({"calibration": {"folders": {"diffusion": ["diffusion_models"]}}}, "t")
        for folders in ({"video": ["video"]}, {"clip": 3}, ["clip"]):
            with self.assertRaises(ConfigError):
                parse({"calibration": {"folders": folders}}, "t")


if __name__ == "__main__":
    unittest.main()
