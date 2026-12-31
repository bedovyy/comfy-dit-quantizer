"""Stage inference for gptaq: yaml override, execution-order probe, fallbacks."""
from __future__ import annotations

import torch

from ditquant.ptq import stages as st


class _Block(torch.nn.Module):
    """q and k share the input; out reads their sum; w1 then w2."""

    def __init__(self, k: int = 8):
        super().__init__()
        self.q = torch.nn.Linear(k, k, bias=False)
        self.k = torch.nn.Linear(k, k, bias=False)
        self.out = torch.nn.Linear(k, k, bias=False)
        self.w1 = torch.nn.Linear(k, k, bias=False)
        self.w2 = torch.nn.Linear(k, k, bias=False)

    def forward(self, x):
        a = self.q(x) + self.k(x)
        b = self.out(a)
        c = self.w1(b)
        return self.w2(c)


class _Seq(torch.nn.Module):
    def __init__(self, k: int = 8):
        super().__init__()
        self.a = torch.nn.Linear(k, k, bias=False)
        self.b = torch.nn.Linear(k, k, bias=False)
        self.c = torch.nn.Linear(k, k, bias=False)

    def forward(self, x):
        return self.c(self.b(self.a(x)))


class _Net(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.blocks = torch.nn.ModuleList([block])


class _Model:
    def __init__(self, net):
        self.model = net


def _group(names=("q", "k", "out", "w1", "w2"), k: int = 8):
    return [
        (f"blocks.0.{n}", f"blocks.0.{n}.weight", "int8_tensorwise", {}, (k, k))
        for n in names
    ]


def _probe(block, names):
    shapes = {f"blocks.0.{n}": (8, 8) for n in names}
    probe = st.StageProbe(shapes)
    probe.attach(_Model(_Net(block)))
    block(torch.randn(2, 8))
    return probe.finish()


def _short(stages_list):
    return [[item[0].split(".")[-1] for item in stage] for stage in stages_list]


def test_probe_groups_layers_that_share_an_input():
    block = _Block()
    order, inputs = _probe(block, ["q", "k", "out", "w1", "w2"])
    assert order == ["blocks.0.q", "blocks.0.k", "blocks.0.out", "blocks.0.w1", "blocks.0.w2"]
    got, source = st.split_stages(_group(), order=order, inputs=inputs)
    assert source == "order"
    assert _short(got) == [["q", "k"], ["out"], ["w1"], ["w2"]]


def test_probe_sequential_block_gives_one_stage_per_layer():
    order, inputs = _probe(_Seq(), ["a", "b", "c"])
    got, source = st.split_stages(_group(["a", "b", "c"]), order=order, inputs=inputs)
    assert source == "order"
    assert _short(got) == [["a"], ["b"], ["c"]]


def test_probe_separates_inplace_mutated_tensor_under_inference_mode():
    """An in-place residual op (`x.add_(...)`) keeps `id(x)` identical, yet must open a new stage."""

    class _InPlaceBlock(torch.nn.Module):
        def __init__(self, k: int = 8):
            super().__init__()
            self.q = torch.nn.Linear(k, k, bias=False)
            self.k = torch.nn.Linear(k, k, bias=False)
            self.mlp = torch.nn.Linear(k, k, bias=False)

        def forward(self, x):
            delta = self.q(x) + self.k(x)
            x.add_(delta)
            return self.mlp(x)

    block = _InPlaceBlock()
    shapes = {f"blocks.0.{n}": (8, 8) for n in ("q", "k", "mlp")}
    probe = st.StageProbe(shapes)
    probe.attach(_Model(_Net(block)))
    with torch.inference_mode():
        block(torch.randn(2, 8))
    order, inputs = probe.finish()
    got, source = st.split_stages(_group(["q", "k", "mlp"]), order=order, inputs=inputs)
    assert source == "order"
    assert _short(got) == [["q", "k"], ["mlp"]]


def test_normalize_arch_name_and_detect_model_arch():
    assert st.normalize_arch_name("Anima") == "anima"
    assert st.normalize_arch_name("Flux2") == "flux2"
    assert st.normalize_arch_name("Krea2") == "krea2"
    assert st.normalize_arch_name("ZImage") == "z_image"
    assert st.normalize_arch_name("MOSSImage") == "moss_image"
    assert st.normalize_arch_name("QwenImage21") == "qwen_image21"
    assert st.normalize_arch_name("WAN21_T2V") == "wan21_t2v"
    assert st.normalize_arch_name("SDXLRefiner") == "sdxl_refiner"
    assert st.normalize_arch_name("CosmosT2IPredict2") == "cosmos_t2i_predict2"
    assert st.normalize_arch_name(None) is None
    assert st.normalize_arch_name("") is None

    class MOSSImage:
        pass

    class _Inner:
        model_config = MOSSImage()

    class _Patcher:
        model = _Inner()

    assert st.detect_model_arch(_Patcher()) == ("MOSSImage", "moss_image")
    assert st.detect_model_arch(object()) == (None, None)


def test_yaml_override_takes_priority_over_the_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("DITQUANT_USER_DIR", str(tmp_path))
    arch_root = tmp_path / "architectures"
    arch_root.mkdir()
    (arch_root / "anima.yaml").write_text(
        "stages:\n  - ['\\.q$', '\\.k$']\n  - ['\\.out$']\n  - ['\\.w1$']\n  - ['\\.w2$']\n",
        encoding="utf-8",
    )
    arch, path = st.load_arch("Anima")
    assert path == arch_root / "anima.yaml"
    got, source = st.split_stages(
        _group(), arch=arch, order=["blocks.0.out"], inputs={}
    )
    assert source == "yaml"
    assert _short(got) == [["q", "k"], ["out"], ["w1"], ["w2"]]


def test_yaml_with_an_unplaced_layer_falls_back_to_the_probe(tmp_path, monkeypatch):
    monkeypatch.setenv("DITQUANT_USER_DIR", str(tmp_path))
    arch_root = tmp_path / "architectures"
    arch_root.mkdir()
    (arch_root / "anima.yaml").write_text("stages:\n  - ['\\.q$']\n", encoding="utf-8")
    arch, _ = st.load_arch("Anima")
    order, inputs = _probe(_Block(), ["q", "k", "out", "w1", "w2"])
    got, source = st.split_stages(_group(), arch=arch, order=order, inputs=inputs)
    assert source == "order"
    assert _short(got)[0] == ["q", "k"]


def test_without_yaml_or_probe_each_layer_is_its_own_stage():
    got, source = st.split_stages(_group())
    assert source == "list"
    assert len(got) == 5


def test_uncalled_layers_go_to_the_last_stage():
    order, inputs = _probe(_Seq(), ["a", "b", "c"])
    order = [n for n in order if n != "blocks.0.b"]
    got, _ = st.split_stages(_group(["a", "b", "c"]), order=order, inputs=inputs)
    assert _short(got) == [["a"], ["c"], ["b"]]


def test_load_arch_matches_canonical_comfy_name_only_no_filename_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("DITQUANT_USER_DIR", str(tmp_path))
    arch_root = tmp_path / "architectures"
    arch_root.mkdir()
    (arch_root / "z_image.yaml").write_text("stages:\n  - ['x']\n", encoding="utf-8")
    arch, path = st.load_arch("ZImage")
    assert path == arch_root / "z_image.yaml" and arch is not None
    # Checkpoint-like stems with extra suffixes must NOT prefix-match.
    assert st.load_arch("z_image_turbo_bf16") == (None, None)
    assert st.load_arch("Flux2") == (None, None)
    assert st.load_arch(None) == (None, None)
    assert st.load_arch("../escape") == (None, None)


def test_stage_probe_recovers_full_anima_six_stages_without_yaml():
    """Anima blocks get identical 6-stage grouping automatically via StageProbe."""

    class _Attn(torch.nn.Module):
        def __init__(self, k: int = 8):
            super().__init__()
            self.q_proj = torch.nn.Linear(k, k, bias=False)
            self.k_proj = torch.nn.Linear(k, k, bias=False)
            self.v_proj = torch.nn.Linear(k, k, bias=False)
            self.output_proj = torch.nn.Linear(k, k, bias=False)

        def forward(self, x):
            return self.output_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    class _Mlp(torch.nn.Module):
        def __init__(self, k: int = 8):
            super().__init__()
            self.layer1 = torch.nn.Linear(k, k, bias=False)
            self.layer2 = torch.nn.Linear(k, k, bias=False)

        def forward(self, x):
            return self.layer2(self.layer1(x))

    class _AnimaBlock(torch.nn.Module):
        def __init__(self, k: int = 8):
            super().__init__()
            self.self_attn = _Attn(k)
            self.cross_attn = _Attn(k)
            self.mlp = _Mlp(k)

        def forward(self, x):
            x = x + self.self_attn(x)
            x = x + self.cross_attn(x)
            return x + self.mlp(x)

    names = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj",
        "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.output_proj",
        "mlp.layer1", "mlp.layer2",
    ]
    order, inputs = _probe(_AnimaBlock(), names)
    group = [(f"blocks.0.{n}", f"blocks.0.{n}.weight", "int8_tensorwise", {}, (8, 8)) for n in names]
    got, source = st.split_stages(group, order=order, inputs=inputs)
    assert source == "order"
    assert len(got) == 6
    assert [i[0].split(".")[-1] for i in got[0]] == ["q_proj", "k_proj", "v_proj"]
    assert [i[0].split(".")[-1] for i in got[1]] == ["output_proj"]
    assert [i[0].split(".")[-1] for i in got[2]] == ["q_proj", "k_proj", "v_proj"]
    assert [i[0].split(".")[-1] for i in got[3]] == ["output_proj"]
    assert [i[0].split(".")[-1] for i in got[4]] == ["layer1"]
    assert [i[0].split(".")[-1] for i in got[5]] == ["layer2"]


def test_a_stage_measures_h_and_delta_on_the_same_quantized_input():
    """GPTAQ's stage pair comes from one pass on the quantized-side input.

    The reference is the block-entry capture; once an earlier stage has been
    quantized (here: the q/k weights are changed) the input `out` sees differs
    from it, and H and dXXT must both be measured on the new input.
    """
    from ditquant.pipeline import _stage_hessian
    from ditquant.ptq.hooks import NativeCapture

    torch.manual_seed(0)
    block = _Block(8)
    model = _Model(_Net(block))
    x = torch.randn(4, 8)
    names = ("q", "k", "out", "w1", "w2")
    shapes = {f"blocks.0.{n}": (8, 8) for n in names}
    group = _group(names)

    cap = NativeCapture(shapes)
    cap.attach(model)
    block(x)
    native = cap.finish()

    with torch.no_grad():
        block.q.weight.mul_(0.5)
        block.k.weight.mul_(0.5)
        out_in = (block.q(x) + block.k(x)).reshape(-1, 8)
    ref = native["blocks.0.out"][0]

    stage = [item for item in group if item[0] == "blocks.0.out"]
    H, dXXT = _stage_hessian(stage, model, native, lambda: block(x), 1 << 30, device="cpu")

    assert torch.allclose(H["blocks.0.out"], out_in.T @ out_in, atol=1e-4)
    assert torch.allclose(dXXT["blocks.0.out"], (ref - out_in).T @ out_in, atol=1e-4)


def test_native_capture_stops_at_its_ram_cap():
    """The gptaq buffer is per_block x steps fp32 inputs; a cap stops it mid-pass."""
    from ditquant.config import ConfigError
    from ditquant.ptq.hooks import NativeCapture

    block = _Block(8)
    model = _Model(_Net(block))
    cap = NativeCapture({"blocks.0.q": (8, 8)}, max_bytes=64)  # one 4x8 fp32 input is 128 B
    cap.attach(model)
    try:
        block(torch.randn(4, 8))
    except ConfigError as exc:
        assert "per_block" in str(exc)
    else:
        raise AssertionError("the cap was not enforced")


class _InPlaceMultiStageBlock(torch.nn.Module):
    """Block with shared-input siblings in stage 0 and stage 2 plus in-place residual."""

    def __init__(self, d: int = 8, mlp_dim: int = 32):
        super().__init__()
        self.q = torch.nn.Linear(d, d, bias=True)
        self.k = torch.nn.Linear(d, d, bias=False)
        self.out = torch.nn.Linear(d, d, bias=False)
        self.gate = torch.nn.Linear(d, mlp_dim, bias=False)
        self.up = torch.nn.Linear(d, mlp_dim, bias=False)
        self.down = torch.nn.Linear(mlp_dim, d, bias=False)

    def forward(self, x, cond, *, rope=None):
        # In-place add tests clone_call protection between ref and quant passes.
        x = x.clone()
        x += 0.1 * cond
        if rope is not None:
            x = x + 0.01 * rope
        h = self.q(x) + self.k(x)
        x = x + self.out(h)
        m = torch.nn.functional.silu(self.gate(x)) * self.up(x)
        return x + self.down(m)


def test_resolve_block_module_finds_indexed_block_and_rejects_top_level():
    from ditquant.ptq.hooks import resolve_block_module

    block = _Block(8)
    model = _Model(_Net(block))
    shapes = {"blocks.0.q": (8, 8), "blocks.0.out": (8, 8)}
    got = resolve_block_module(model, shapes)
    assert got is not None
    path, mod = got
    assert path == "blocks.0" and mod is block

    # Non-indexed top-level linear must return None (never replay the root model).
    class _TopOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8, bias=False)

    assert resolve_block_module(_Model(_TopOnly()), {"proj": (8, 8)}) is None

    # Block storing its linears inside an nn.ModuleDict (e.g. MOSSImage
    # `layers.1.proj.{qkv,o,ffn_up_gate,ffn_down}`) must resolve to the indexed
    # enclosing Block (`layers.0`), never the non-callable ModuleDict `layers.0.proj`.
    class _DictBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.ModuleDict(
                {
                    "qkv": torch.nn.Linear(8, 24, bias=False),
                    "o": torch.nn.Linear(8, 8, bias=False),
                }
            )

        def forward(self, x):
            q, _, _ = self.proj["qkv"](x).chunk(3, dim=-1)
            return x + self.proj["o"](q)

    class _DictNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_DictBlock()])

    dict_net = _DictNet()
    got_dict = resolve_block_module(
        _Model(dict_net),
        {"layers.0.proj.qkv": (24, 8), "layers.0.proj.o": (8, 8)},
    )
    assert got_dict is not None
    assert got_dict[0] == "layers.0" and got_dict[1] is dict_net.layers[0]


def test_block_input_capture_dedups_shared_conditioning_and_flags_out_kwargs():
    from ditquant.ptq.hooks import BlockInputCapture

    block = _InPlaceMultiStageBlock(8, 32)
    cap = BlockInputCapture(block, max_bytes=1 << 20)
    cap.attach()
    rope = torch.randn(4, 8)
    cond = torch.randn(4, 8)
    for _ in range(4):
        block(torch.randn(4, 8), cond, rope=rope)
    cap.detach()

    # 4 calls x (4*8*4=128 B) for x + 1x128 B for cond + 1x128 B for rope = 768 B
    # (without dedup it would be 4 * 3 * 128 = 1536 B).
    assert len(cap.calls) == 4
    assert cap.replay_safe is True
    assert cap.bytes == 6 * 128

    # Mutating `*_out` kwarg marks capture unsafe for isolated replay.
    class _KvBlock(torch.nn.Module):
        def forward(self, x, kv_out=None):
            return x

    kv_cap = BlockInputCapture(_KvBlock())
    kv_cap.attach()
    kv_cap.block_module(torch.randn(2, 4), kv_out=torch.zeros(2, 4))
    kv_cap.detach()
    assert kv_cap.replay_safe is False


def test_stage_hessian_block_replay_matches_native_capture_and_dedups_siblings():
    from ditquant.ptq.hooks import BlockInputCapture, NativeCapture, resolve_modules
    from ditquant.sequential import stage_hessian, stage_hessian_block_replay

    torch.manual_seed(42)
    block = _InPlaceMultiStageBlock(8, 32)
    model = _Model(_Net(block))
    shapes = {
        "blocks.0.q": (8, 8),
        "blocks.0.k": (8, 8),
        "blocks.0.out": (8, 8),
        "blocks.0.gate": (32, 8),
        "blocks.0.up": (32, 8),
        "blocks.0.down": (8, 32),
    }
    group = [(n, n + ".weight", "int8_tensorwise", {}, shapes[n]) for n in shapes]
    rope = torch.randn(4, 8)
    cond = torch.randn(4, 8)
    xs = [torch.randn(4, 8) for _ in range(3)]

    def run_all():
        for x in xs:
            block(x, cond, rope=rope)

    # Pass 0: capture BOTH NativeCapture (reference) and BlockInputCapture (Stage 2)
    nat_cap = NativeCapture(shapes)
    blk_cap = BlockInputCapture(block)
    nat_cap.attach(model)
    blk_cap.attach()
    run_all()
    native = nat_cap.finish()
    blk_cap.detach()

    # Block-entry capture stores much less RAM than internal NativeCapture (which stores 32-ch `down`).
    assert blk_cap.bytes < nat_cap.bytes

    # Save original stage 0+1 weights, then perturb them (simulating quantization of earlier stages).
    block_mods = resolve_modules(model, shapes)
    orig_weights = {
        "blocks.0.q": block.q.weight.detach().clone(),
        "blocks.0.k": block.k.weight.detach().clone(),
        "blocks.0.out": block.out.weight.detach().clone(),
    }
    with torch.no_grad():
        block.q.weight.mul_(0.7)
        block.k.weight.mul_(1.2)
        block.out.weight.mul_(0.8)

    # Stage 2: siblings `gate` and `up` share BOTH X_q and X_ref
    stage2 = [item for item in group if item[0] in ("blocks.0.gate", "blocks.0.up")]
    H_ref, D_ref = stage_hessian(stage2, model, native, run_all, 1 << 30, device="cpu")
    H_rep, D_rep = stage_hessian_block_replay(
        stage2, model, block, blk_cap, block_mods, orig_weights, 1 << 30, device="cpu"
    )
    for lname in ("blocks.0.gate", "blocks.0.up"):
        assert torch.allclose(H_rep[lname].unpack(), H_ref[lname], atol=1e-4)
        assert torch.allclose(D_rep[lname], D_ref[lname], atol=1e-4)
        assert bool(D_rep[lname].abs().any())
    # CoD dedup: siblings share identical underlying storage for both H and dXXT!
    assert H_rep["blocks.0.gate"].data.data_ptr() == H_rep["blocks.0.up"].data.data_ptr()
    assert D_rep["blocks.0.gate"].data_ptr() == D_rep["blocks.0.up"].data_ptr()

    # Stage 3: `down` (wide 32-ch MLP input) after also perturbing gate/up
    orig_weights["blocks.0.gate"] = block.gate.weight.detach().clone()
    orig_weights["blocks.0.up"] = block.up.weight.detach().clone()
    with torch.no_grad():
        block.gate.weight.mul_(0.9)
        block.up.weight.mul_(1.1)
    stage3 = [item for item in group if item[0] == "blocks.0.down"]
    H_ref3, D_ref3 = stage_hessian(stage3, model, native, run_all, 1 << 30, device="cpu")
    H_rep3, D_rep3 = stage_hessian_block_replay(
        stage3, model, block, blk_cap, block_mods, orig_weights, 1 << 30, device="cpu"
    )
    assert torch.allclose(H_rep3["blocks.0.down"].unpack(), H_ref3["blocks.0.down"], atol=1e-4)
    assert torch.allclose(D_rep3["blocks.0.down"], D_ref3["blocks.0.down"], atol=1e-4)


def test_delta_shared_tracker_materializes_on_divergence():
    """If two layers share inputs on step 0 but diverge on step 1, both stay exact."""
    from ditquant.ptq.hooks import HessianCollector

    class _DivBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(8, 8, bias=False)
            self.b = torch.nn.Linear(8, 8, bias=False)

        def forward(self, x1, x2):
            return self.a(x1) + self.b(x2)

    torch.manual_seed(7)
    blk = _DivBlock()
    model = _Model(_Net(blk))
    shapes = {"blocks.0.a": (8, 8), "blocks.0.b": (8, 8)}

    x0 = torch.randn(4, 8)
    r0 = torch.randn(4, 8)
    x1a, x1b = torch.randn(4, 8), torch.randn(4, 8)
    r1a, r1b = torch.randn(4, 8), torch.randn(4, 8)

    col = HessianCollector(shapes, streaming_native=True, device="cpu", dedup=True)
    col.attach(model)
    # Step 0: identical x and identical ref -> b aliases a
    col.set_step_native({"blocks.0.a": [r0], "blocks.0.b": [r0]})
    blk(x0, x0)
    col.clear_step_native()
    assert col.aliased_layers == 1
    # Step 1: diverge -> b materializes and computes exact independent H and dXXT
    col.set_step_native({"blocks.0.a": [r1a], "blocks.0.b": [r1b]})
    blk(x1a, x1b)
    col.clear_step_native()
    D = col.take_delta()
    H = col.finish()

    assert torch.allclose(H["blocks.0.a"], x0.T @ x0 + x1a.T @ x1a, atol=1e-4)
    assert torch.allclose(H["blocks.0.b"], x0.T @ x0 + x1b.T @ x1b, atol=1e-4)
    assert torch.allclose(D["blocks.0.a"], (r0 - x0).T @ x0 + (r1a - x1a).T @ x1a, atol=1e-4)
    assert torch.allclose(D["blocks.0.b"], (r0 - x0).T @ x0 + (r1b - x1b).T @ x1b, atol=1e-4)


def test_gptaq_none_delta_matches_gptq_and_reuses_state_cache():
    from ditquant.ptq.algo.gptaq import GPTAQ, STATS, reset_stats
    from ditquant.ptq.algo.gptq import GPTQ
    from ditquant.quant_type import get as get_type
    from ditquant.quant_type.base import QuantContext

    torch.manual_seed(0)
    w = torch.randn(16, 16)
    x = torch.randn(32, 16)
    H = x.T @ x
    qt = get_type("int8_tensorwise")
    ctx = QuantContext(scale="amax", algorithm="gptaq", options={"convrot": False})
    grid = qt.freeze(w, ctx)

    reset_stats()
    ga = GPTAQ()
    st_a = ga.prepare(w, H, {"dXXT": None})
    out_a = ga.run(w, grid, qt, st_a)
    assert STATS["skipped"] == 1

    gq = GPTQ()
    st_q = gq.prepare(w, H)
    out_q = gq.run(w, grid, qt, st_q)
    assert torch.equal(out_a, out_q)

    # Verify pipeline._quantize reuses state_cache across siblings sharing H and dXXT.
    from ditquant.config import Config
    from ditquant.pipeline import _quantize

    cfg = Config(default="keep", rules=(), algorithm="gptaq", calibration={"mode": "sequential"})
    dxxt = torch.randn(16, 16) * 0.05
    w2 = torch.randn(16, 16) * 3.0  # distinct weight scale -> distinct grid_step
    cache: dict = {}
    ck = (H.data_ptr(), dxxt.data_ptr())
    _quantize(
        w, qt, ctx, "blocks.0.q", {"blocks.0.q": H}, cfg, torch.device("cpu"), True,
        {"dXXT": dxxt}, H_preloaded=H, state_cache=cache, canon_key=ck, cache_state=True,
    )
    assert "key" in cache and cache["key"][0] == ck
    cached_u_ptr = cache["state"][0].data_ptr()
    q2_cached = _quantize(
        w2, qt, ctx, "blocks.0.k", {"blocks.0.k": H}, cfg, torch.device("cpu"), True,
        {"dXXT": dxxt}, H_preloaded=H, state_cache=cache, canon_key=ck, cache_state=False,
    )
    assert cache["state"][0].data_ptr() == cached_u_ptr
    q2_fresh = _quantize(
        w2, qt, ctx, "blocks.0.k", {"blocks.0.k": H}, cfg, torch.device("cpu"), True,
        {"dXXT": dxxt}, H_preloaded=H, state_cache=None,
    )
    assert torch.equal(q2_cached.dequantize(), q2_fresh.dequantize())


def test_block_chain_probe_linear_and_flux_boundary_detection():
    from ditquant.ptq.hooks import BlockChainProbe, BlockInputCapture

    class _DoubleBlock(torch.nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.img_lin = torch.nn.Linear(d, d, bias=False)
            self.txt_lin = torch.nn.Linear(d, d, bias=False)

        def forward(self, *, img, txt, vec, transformer_options=None):
            return img + self.img_lin(img + vec), txt + self.txt_lin(txt)

    class _SingleBlock(torch.nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.lin = torch.nn.Linear(d, d, bias=False)

        def forward(self, img, *, vec, transformer_options=None):
            return img + self.lin(img + vec)

    class _FluxLike(torch.nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.double_blocks = torch.nn.ModuleList([_DoubleBlock(d), _DoubleBlock(d)])
            self.single_blocks = torch.nn.ModuleList([_SingleBlock(d), _SingleBlock(d)])

        def forward(self, img, txt, vec, sigma_t):
            opts = {"sigmas": sigma_t, "cond_or_uncond": [0]}
            for i, blk in enumerate(self.double_blocks):
                opts["block_index"] = i
                img, txt = blk(img=img, txt=txt, vec=vec, transformer_options=opts)
            # Boundary op: concat changes tensor identity and arity!
            x = torch.cat([txt, img], dim=1)
            for i, blk in enumerate(self.single_blocks):
                opts["block_index"] = i
                x = blk(x, vec=vec, transformer_options=opts)
            return x

    torch.manual_seed(0)
    net = _FluxLike(8)
    all_blocks = [
        (0, net.double_blocks[0]),
        (1, net.double_blocks[1]),
        (2, net.single_blocks[0]),
        (3, net.single_blocks[1]),
    ]
    probe = BlockChainProbe(all_blocks)
    cap0 = BlockInputCapture(net.double_blocks[0])
    probe.attach()
    cap0.attach()
    vec = torch.randn(1, 1, 8)
    imgs = [torch.randn(1, 4, 8), torch.randn(1, 4, 8)]
    txts = [torch.randn(1, 2, 8), torch.randn(1, 2, 8)]
    sigmas = [torch.tensor([1.0]), torch.tensor([0.5])]
    for img, txt, sig in zip(imgs, txts, sigmas):
        net(img, txt, vec, sig)
    cap0.detach()
    end_gi, edges = probe.finish()

    # Must chain double_blocks[0] -> double_blocks[1] and break cleanly at torch.cat!
    assert end_gi == 1 and len(edges) == 1

    # Verify edge advances per-step sigmas & updates block_index 0 -> 1 while sharing vec by ref.
    orig_vec_ref = cap0.calls[1][1]["vec"][1]
    out1 = net.double_blocks[0](**cap0.materialize_call(1)[1])
    next_call1 = edges[0].apply(cap0.calls[1], out1)
    assert next_call1[1]["vec"][1] is orig_vec_ref
    assert next_call1[1]["transformer_options"]["block_index"] == 1
    assert torch.equal(next_call1[1]["transformer_options"]["sigmas"][1], sigmas[1])

    # Re-probing from single_blocks[0] must chain single_blocks[0] -> single_blocks[1].
    probe2 = BlockChainProbe(all_blocks[2:])
    probe2.attach()
    net(imgs[0], txts[0], vec, sigmas[0])
    # Call-0 tensor references must be released by the end of the first forward
    # so no activation outlives `forward()` / `malloc_graph_scope()`.
    assert probe2._keep_by_gi == {}
    end_gi2, edges2 = probe2.finish()
    assert end_gi2 == 3 and len(edges2) == 1


def test_dual_stream_chain_matches_true_full_model_fp_vs_quant_dxxt():
    """Stage 3 dual-stream propagation must produce exact upstream FP vs Q dXXT on block 1."""
    from ditquant.ptq.hooks import BlockChainProbe, BlockInputCapture, resolve_modules
    from ditquant.sequential import advance_block_calls, stage_hessian_block_replay

    class _ThreeBlockNet(torch.nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Block(d), _Block(d)])

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return x

    torch.manual_seed(123)
    net = _ThreeBlockNet(8)
    model = _Model(net)
    xs = [torch.randn(4, 8) for _ in range(3)]

    # 1) Ground-truth FP activations of block 1 (before any quantization)
    b1_fp_stage0 = []
    b1_fp_out = []
    with torch.no_grad():
        for x in xs:
            h0 = net.blocks[0](x)
            b1_fp_stage0.append(h0.clone())
            b1_fp_out.append((net.blocks[1].q(h0) + net.blocks[1].k(h0)).clone())

    # 2) Pass 0 at block 0: capture block 0 entry + probe chain
    probe = BlockChainProbe([(0, net.blocks[0]), (1, net.blocks[1])])
    q_cap = BlockInputCapture(net.blocks[0])
    probe.attach()
    q_cap.attach()
    with torch.no_grad():
        for x in xs:
            net(x)
    q_cap.detach()
    end_gi, edges = probe.finish()
    assert end_gi == 1 and len(edges) == 1

    fp_cap = q_cap.clone_snapshot()
    b0_shapes = {f"blocks.0.{n}": (8, 8) for n in ("q", "k", "out", "w1", "w2")}
    b0_mods = resolve_modules(model, b0_shapes)
    b0_orig = {f"blocks.0.{n}": getattr(net.blocks[0], n).weight.detach().clone() for n in ("q", "k", "out", "w1", "w2")}

    # Quantize (perturb) all weights of block 0!
    with torch.no_grad():
        for n in ("q", "k", "out", "w1", "w2"):
            getattr(net.blocks[0], n).weight.mul_(0.85)

    # Advance fp_cap (with original block 0 weights) and q_cap (with quantized block 0 weights)
    advance_block_calls(net.blocks[0], fp_cap, edges[0], prior_modules=b0_mods, orig_weights=b0_orig)
    advance_block_calls(net.blocks[0], q_cap, edges[0])

    # Ground-truth quantized-prefix activations entering block 1
    b1_q_stage0 = []
    with torch.no_grad():
        for x in xs:
            b1_q_stage0.append(net.blocks[0](x).clone())

    # Measure block 1 Stage 0 (q, k) with dual-stream fp_cap vs q_cap!
    b1_shapes = {f"blocks.1.{n}": (8, 8) for n in ("q", "k", "out", "w1", "w2")}
    b1_mods = resolve_modules(model, b1_shapes)
    stage0_b1 = [
        ("blocks.1.q", "blocks.1.q.weight", "int8_tensorwise", {}, (8, 8)),
        ("blocks.1.k", "blocks.1.k.weight", "int8_tensorwise", {}, (8, 8)),
    ]
    H0, D0 = stage_hessian_block_replay(
        stage0_b1, model, net.blocks[1], q_cap, b1_mods, {}, 1 << 30, device="cpu", fp_cap=fp_cap
    )
    want_H0 = sum(xq.T @ xq for xq in b1_q_stage0)
    want_D0 = sum((xf - xq).T @ xq for xf, xq in zip(b1_fp_stage0, b1_q_stage0))
    assert bool(want_D0.abs().any()), "upstream error must be non-zero on block 1 stage 0"
    for lname in ("blocks.1.q", "blocks.1.k"):
        assert torch.allclose(H0[lname].unpack(), want_H0, atol=1e-4)
        assert torch.allclose(D0[lname], want_D0, atol=1e-4)

    # Now perturb block 1 Stage 0 (q, k) and check Stage 1 (out): must reflect BOTH block 0 AND block 1 stage 0 drift!
    b1_orig = {
        "blocks.1.q": net.blocks[1].q.weight.detach().clone(),
        "blocks.1.k": net.blocks[1].k.weight.detach().clone(),
    }
    with torch.no_grad():
        net.blocks[1].q.weight.mul_(0.9)
        net.blocks[1].k.weight.mul_(1.1)
    b1_q_out = [
        (net.blocks[1].q(xq) + net.blocks[1].k(xq)).detach() for xq in b1_q_stage0
    ]
    stage1_b1 = [("blocks.1.out", "blocks.1.out.weight", "int8_tensorwise", {}, (8, 8))]
    H1, D1 = stage_hessian_block_replay(
        stage1_b1, model, net.blocks[1], q_cap, b1_mods, b1_orig, 1 << 30, device="cpu", fp_cap=fp_cap
    )
    want_H1 = sum(xq.T @ xq for xq in b1_q_out)
    want_D1 = sum((xf - xq).T @ xq for xf, xq in zip(b1_fp_out, b1_q_out))
    assert torch.allclose(H1["blocks.1.out"].unpack(), want_H1, atol=1e-4)
    assert torch.allclose(D1["blocks.1.out"], want_D1, atol=1e-4)


def test_block_input_capture_non_raising_overflow_clears_safely():
    from ditquant.ptq.hooks import BlockInputCapture

    block = _Block(8)
    cap = BlockInputCapture(block, max_bytes=64, raise_on_overflow=False)
    cap.attach()
    block(torch.randn(4, 8))  # 128 B > 64 B -> must NOT raise
    cap.detach()
    assert cap.overflow is True
    assert cap.replay_safe is False
    assert cap.calls == [] and cap.bytes == 0


def test_gptaq_chain_start_uses_non_raising_overflow_and_respects_dual_stream_ram_cap():
    """Verify GPTAQ's chain-start block capture guards both 1x overflow fallback and 2x dual-stream RAM cap."""
    import inspect

    from ditquant import sequential as seqmod
    from ditquant.ptq.hooks import BlockInputCapture

    src = inspect.getsource(seqmod.run_sequential)
    assert "BlockInputCapture(\n                            block_mod, max_bytes=max_bytes, raise_on_overflow=False" in src
    assert "block_cap.bytes * 2 <= max_bytes" in src
    assert "not block_cap.overflow" in src

    # Behavioral check: a capture that fits 1x (128 B <= 200 B) does not overflow,
    # while 2x (256 B > 200 B) rightly disables dual-stream cloning.
    block = _Block(8)
    cap = BlockInputCapture(block, max_bytes=200, raise_on_overflow=False)
    cap.attach()
    block(torch.randn(4, 8))  # 128 B
    cap.detach()
    assert not cap.overflow and cap.bytes == 128
    assert cap.bytes * 2 > 200

