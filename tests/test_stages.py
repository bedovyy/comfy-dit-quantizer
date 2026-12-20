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


def test_yaml_override_takes_priority_over_the_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "_ARCH_DIR", tmp_path)
    (tmp_path / "anima.yaml").write_text(
        "stages:\n  - ['\\.q$', '\\.k$']\n  - ['\\.out$']\n  - ['\\.w1$']\n  - ['\\.w2$']\n",
        encoding="utf-8",
    )
    arch, name = st.load_arch("anima-turbo")
    assert name == "anima.yaml"
    got, source = st.split_stages(
        _group(), arch=arch, order=["blocks.0.out"], inputs={}
    )
    assert source == "yaml"
    assert _short(got) == [["q", "k"], ["out"], ["w1"], ["w2"]]


def test_yaml_with_an_unplaced_layer_falls_back_to_the_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "_ARCH_DIR", tmp_path)
    (tmp_path / "anima.yaml").write_text("stages:\n  - ['\\.q$']\n", encoding="utf-8")
    arch, _ = st.load_arch("anima-turbo")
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


def test_load_arch_matches_the_longest_existing_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(st, "_ARCH_DIR", tmp_path)
    (tmp_path / "z_image.yaml").write_text("stages:\n  - ['x']\n", encoding="utf-8")
    arch, name = st.load_arch("z_image_turbo_bf16")
    assert name == "z_image.yaml" and arch is not None
    assert st.load_arch("flux2-klein-4b") == (None, None)
    assert st.load_arch(None) == (None, None)
    # The real file name splits into ["flux", "2", ...] and must still find flux2.yaml.
    (tmp_path / "flux2.yaml").write_text("stages:\n  - ['x']\n", encoding="utf-8")
    arch, name = st.load_arch("flux-2-klein-4b")
    assert name == "flux2.yaml" and arch is not None


def test_shipped_anima_yaml_places_every_anima_layer():
    names = [
        "blocks.0.self_attn.q_proj",
        "blocks.0.self_attn.k_proj",
        "blocks.0.self_attn.v_proj",
        "blocks.0.self_attn.output_proj",
        "blocks.0.cross_attn.q_proj",
        "blocks.0.cross_attn.k_proj",
        "blocks.0.cross_attn.v_proj",
        "blocks.0.cross_attn.output_proj",
        "blocks.0.mlp.layer1",
        "blocks.0.mlp.layer2",
    ]
    arch, name = st.load_arch("anima-turbo")
    assert name == "anima.yaml"
    group = [(n, n + ".weight", "int8_tensorwise", {}, (8, 8)) for n in names]
    got, source = st.split_stages(group, arch=arch)
    assert source == "yaml"
    assert len(got) == 6
    assert [i[0].split(".")[-1] for i in got[0]] == ["q_proj", "k_proj", "v_proj"]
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
