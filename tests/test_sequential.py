"""Sequential calibration: block grouping and layer resolution."""
import torch

from ditquant.config import Config, ConfigError, Rule
from ditquant.pipeline import _block_key, validate_plan
from ditquant.ptq.hooks import ModuleIndex, linear_like, resolve_modules


def test_block_key_orders_blocks_numerically():
    names = [
        "model.diffusion_model.blocks.10.self_attn.q_proj",
        "model.diffusion_model.blocks.2.self_attn.q_proj",
        "model.diffusion_model.blocks.1.self_attn.q_proj",
    ]
    assert sorted(names, key=_block_key) == [
        "model.diffusion_model.blocks.1.self_attn.q_proj",
        "model.diffusion_model.blocks.2.self_attn.q_proj",
        "model.diffusion_model.blocks.10.self_attn.q_proj",
    ]


def test_flux_double_and_single_blocks_are_their_own_groups():
    assert _block_key("double_blocks.0.img_attn.qkv") == _block_key("double_blocks.0.img_mlp.0")
    assert _block_key("single_blocks.0.linear1") == _block_key("single_blocks.0.linear2")
    assert _block_key("double_blocks.0.img_attn.qkv") != _block_key("single_blocks.0.linear1")


def test_block_key_keeps_one_key_per_block():
    keys = {
        _block_key("model.diffusion_model.blocks.7.self_attn.q_proj"),
        _block_key("model.diffusion_model.blocks.7.mlp.0"),
        _block_key("model.diffusion_model.blocks.8.mlp.0"),
    }
    assert len(keys) == 2


def test_block_key_sorts_tail_last():
    keys = ["~" + "final_layer.linear", "model.diffusion_model.blocks.3.mlp.0"]
    assert sorted(keys, key=_block_key)[0].endswith("blocks.3.mlp.0")


def test_per_block_none_means_every_prompt_in_the_file():
    from ditquant.pipeline import resolve_per_block

    prompts = ["p%d" % i for i in range(30)]
    assert resolve_per_block(None, prompts) == 30
    assert resolve_per_block(1, prompts) == 1
    assert resolve_per_block(4, prompts) == 4


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        self.model.final_layer = torch.nn.Module()
        self.model.final_layer.linear = torch.nn.Linear(4, 8)


def test_resolve_modules_matches_the_suffix_comfyui_kept():
    model = _Tiny()
    found = resolve_modules(
        model,
        {
            "model.diffusion_model.blocks.0": (4, 4),
            "model.diffusion_model.final_layer.linear": (8, 4),
        },
    )
    assert found["model.diffusion_model.blocks.0"] is model.model.blocks[0]
    assert found["model.diffusion_model.final_layer.linear"] is model.model.final_layer.linear


def test_resolve_modules_maps_a_bare_net_root():
    """anima-base-v1.0 stores tensors under `net.` but loads under diffusion_model."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.diffusion_model = torch.nn.Module()
    model.model.diffusion_model.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    found = resolve_modules(model, {"net.blocks.0": (4, 4)})
    assert found["net.blocks.0"] is model.model.diffusion_model.blocks[0]


def test_resolve_modules_maps_a_bare_root() -> None:
    """flux-2-klein ships `double_blocks.` with no root at all."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.diffusion_model = torch.nn.Module()
    model.model.diffusion_model.double_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    found = resolve_modules(model, {"double_blocks.0": (4, 4)})
    assert found["double_blocks.0"] is model.model.diffusion_model.double_blocks[0]


def test_resolve_modules_reports_a_missing_layer():
    try:
        resolve_modules(_Tiny(), {"model.diffusion_model.blocks.9": (4, 4)})
    except KeyError as exc:
        assert "blocks.9" in str(exc)
    else:
        raise AssertionError("expected a KeyError")


def test_resolve_modules_uses_the_shape_to_pick_between_adapters():
    """Anima has `blocks.0.cross_attn.q_proj` in the trunk and in llm_adapter."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.diffusion_model = torch.nn.Module()
    model.model.diffusion_model.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 8)])
    model.model.diffusion_model.llm_adapter = torch.nn.Module()
    model.model.diffusion_model.llm_adapter.blocks = torch.nn.ModuleList(
        [torch.nn.Linear(16, 16)]
    )
    found = resolve_modules(model, {"net.blocks.0": (8, 16)})
    assert found["net.blocks.0"] is model.model.diffusion_model.blocks[0]


def test_resolve_modules_refuses_a_shape_the_model_does_not_have():
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 8)])
    try:
        resolve_modules(model, {"net.blocks.0": (16, 16)})
    except KeyError as exc:
        assert "not (16, 16)" in str(exc)
    else:
        raise AssertionError("expected a KeyError")


def test_resolve_modules_refuses_to_guess_between_equals():
    """Same suffix, same shape, same depth: there is no honest answer."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    for side in ("a", "b"):
        branch = torch.nn.Module()
        branch.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        setattr(model.model, side, branch)
    index = ModuleIndex(model)
    try:
        index.resolve("blocks.0", (4, 4))
    except KeyError as exc:
        assert "several modules" in str(exc)
    else:
        raise AssertionError("expected a KeyError")


def test_linear_like_keeps_embeddings_out():
    assert linear_like(torch.nn.Linear(4, 4))
    assert not linear_like(torch.nn.Embedding(4, 4))


def test_linear_like_accepts_a_module_that_only_looks_like_a_linear():
    """ComfyUI's quantized linear is not an nn.Linear subclass."""

    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = 4
            self.out_features = 4
            self.weight = torch.nn.Parameter(torch.zeros(4, 4))

    assert linear_like(Wrapped())


def test_linear_shapes_drops_2d_weights_that_are_not_linears():
    """A table in a block has a 2-D weight but no GEMM behind it."""
    from ditquant.ptq.hooks import linear_shapes

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.model.blocks.add_module("table", torch.nn.Embedding(8, 4))

    kept, nonlinear = linear_shapes(
        _Net(), {"blocks.0": (4, 4), "blocks.table": (8, 4)}
    )
    assert sorted(kept) == ["blocks.0"]
    assert nonlinear == ["blocks.table"]


def test_global_gptaq_is_refused_before_the_calibration_runs():
    """gptaq has no delta in global mode; that must be an error, not a gptq run."""
    cfg = Config(default="int8_tensorwise", algorithm="gptaq", calibration={"mode": "global"})
    try:
        validate_plan(cfg)
    except ConfigError as exc:
        assert "sequential" in str(exc)
    else:
        raise AssertionError("global gptaq was accepted")

    # Sequential is the mode it works in, and gptq is fine either way.
    validate_plan(Config(default="int8_tensorwise", algorithm="gptaq",
                         calibration={"mode": "sequential"}))
    validate_plan(Config(default="int8_tensorwise", algorithm="gptq",
                         calibration={"mode": "global"}))


def test_a_rule_that_names_gptaq_counts_even_when_the_default_does_not():
    from ditquant.config import Rule

    cfg = Config(
        default="keep",
        algorithm="gptq",
        rules=(Rule(match=("mlp",), policy="int8_tensorwise", algorithm="gptaq"),),
        calibration={"mode": "global"},
    )
    try:
        validate_plan(cfg)
    except ConfigError as exc:
        assert "gptaq" in str(exc)
    else:
        raise AssertionError("gptaq on a rule was accepted in global mode")

    # A rule that keeps its layers cannot reach the algorithm at all.
    validate_plan(Config(default="keep", algorithm="gptq",
                         rules=(Rule(match=("mlp",), policy="keep", algorithm="gptaq"),),
                         calibration={"mode": "global"}))


def test_validate_plan_refuses_sequential_with_a_hessian_dir():
    cfg = Config(
        default="int8_tensorwise",
        algorithm="gptq",
        calibration={"mode": "sequential", "global": {"hessian_dir": "/h"}},
    )
    try:
        validate_plan(cfg)
    except ConfigError as exc:
        assert "hessian_dir" in str(exc)
    else:
        raise AssertionError("sequential + hessian_dir was accepted")


def test_validate_plan_refuses_actorder_with_carry_off_on_a_grouped_format():
    bad = Config(
        default="asym_w4a8_int8",
        algorithm="gptq",
        calibration={"mode": "global", "ptq": {"actorder": True, "carry": False}},
    )
    try:
        validate_plan(bad)
    except ConfigError as exc:
        assert "actorder" in str(exc)
    else:
        raise AssertionError("actorder + carry:false on a grouped format was accepted")
    # ldlq has no block to cap and int8_tensorwise has no group limit.
    validate_plan(Config(default="asym_w4a8_int8", algorithm="ldlq",
                         calibration={"mode": "global", "ptq": {"actorder": True, "carry": False}}))
    validate_plan(Config(default="int8_tensorwise", algorithm="gptq",
                         calibration={"mode": "global", "ptq": {"actorder": True, "carry": False}}))
    # actorder='group' preserves scale groups for fit_group formats (safe with carry:false),
    # while formats that fall back to global order (mxfp8, nvfp4 without scale_sweep) are rejected.
    grp_cal = {"mode": "global", "ptq": {"actorder": "group", "carry": False}}
    validate_plan(Config(default="asym_w4a8_int8", algorithm="gptq", calibration=grp_cal))
    validate_plan(Config(default="nvfp4", algorithm="gptq", calibration=grp_cal))
    for bad_group_cfg in (
        Config(default="mxfp8", algorithm="gptq", calibration=grp_cal),
        Config(
            rules=[Rule(("",), "nvfp4", options={"scale_sweep": False})],
            algorithm="gptq",
            calibration=grp_cal,
        ),
    ):
        try:
            validate_plan(bad_group_cfg)
        except ConfigError as exc:
            assert "actorder" in str(exc)
        else:
            raise AssertionError(
                f"global fallback actorder='group' + carry:false accepted: {bad_group_cfg}"
            )


def test_the_block_cap_only_applies_when_carry_is_off():
    from ditquant.pipeline import algorithm_block
    from ditquant.quant_type import get
    from ditquant.quant_type.base import QuantContext

    qtype = get("asym_w4a8_int8")
    ctx = QuantContext(scale="amax", algorithm="gptq")

    class _Cfg:
        def __init__(self, **ptq):
            self.calibration = {"ptq": ptq}

    assert algorithm_block(_Cfg(block=128, carry=True), qtype, ctx) == 128
    assert algorithm_block(_Cfg(block=128, carry=False), qtype, ctx) == 16
