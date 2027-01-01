"""Which checkpoint layers are worth quantizing, from names and shapes alone.

Nothing here needs the model: a checkpoint is a bag of tensors and these rules
decide what each one is. That keeps quantization without calibration working on
any file ComfyUI can write, and it gives a calibrated build the same answer for
everything except the checks that need a live module (see `hooks.linear_like`).

The two structural rules come from ComfyOrg's `quant_int8_convrot.py`, which
reached them after the allowlist approach kept breaking:

  * a layer counts as being inside a block when an integer segment has named
    structure after it -- `blocks.5.attn.q` yes, `tmlp.0` no (that integer is a
    Sequential index). No table of block names is needed.
  * everything else that is not a per-token GEMM is denied by name: rope and
    position tables, input embedders, gate/router logits, the M=1 timestep MLP,
    output heads, and the modulation branches that feed every block.
"""
from __future__ import annotations

import re

DENY = re.compile(
    r"scale_shift|rope|rotary|rel_pos|pos_?embed|embedder|"
    r"embed_tokens|word_embeddings|token_embedding|(?:^|_)embed(?:_|$)|"
    r"gate_logits|router|routing|logit|temperature|"
    r"(?:^|_)time|(?:^|_)temb(?:_|$)|(?:^|_)t_emb(?:_|$)|guidance|register|refiner_blocks|token_refiner|adapter|"
    r"adaln|modulation|"
    r"(?:^|_)norm|"
    r"(?:^|_)(?:final|head|proj_out|out_layer)(?:_|$)",
    re.IGNORECASE,
)

# A GEMM this narrow is launch-bound; a quantized kernel only loses there.
MIN_OUT = 8


def block_of(layer: str) -> str | None:
    """`net.blocks.0.self_attn.q_proj` -> `net.blocks.0000`; None outside a block.

    The index is zero-padded so groups sort in numeric order. Requiring the
    container to be called `blocks` would be a per-architecture table: Flux
    calls its two families `double_blocks` and `single_blocks`, MOSS calls its
    only one `layers`, and the next model invents another name.
    """
    parts = layer.split(".")
    for i, part in enumerate(parts[:-1]):
        if part.isdigit():
            return ".".join(parts[:i]) + f".{int(part):04d}"
    return None


def deny_tokens(layer: str) -> set[str]:
    """The denylist words that fired on this layer, e.g. `{"adaln", "modulation"}`.

    Scans per dot-separated segment — matching `rejected()` — so segment-anchored
    patterns like `(?:^|_)norm`, `(?:^|_)time`, and `(?:^|_)(?:final|head)(?:_|$)`
    extract their tokens consistently for both CLI overrides and WebUI inspection.
    """
    return {
        m.group(0).strip("_").lower()
        for part in layer.split(".")
        for m in DENY.finditer(part)
    }


def overrides_deny(layer: str, patterns) -> bool:
    """Whether a rule may quantize this denied layer anyway.

    It may when the pattern contains the word that fired: `adaln_modulation`
    does, `blocks.` does not. That keeps `match: ["blocks."]` meaning "every
    GEMM in the blocks" -- which is what the person writing it meant -- while
    leaving a way to ask for the modulation branches by name.
    """
    return any(token in pattern.lower() for pattern in patterns for token in deny_tokens(layer))


def rejected(layer: str, shape: tuple[int, ...]) -> str | None:
    """Why this layer should keep its precision, or None to go ahead.

    These are defaults, not laws: a rule that names a layer wins over them.
    The physical constraints (rank, alignment) are enforced separately because
    no configuration can make an unaligned layer quantizable.
    """
    if len(shape) != 2:
        return "not-2d"
    if shape[0] < MIN_OUT:
        return "small-N"
    if block_of(layer) is None:
        return "not-in-indexed-block"
    if any(DENY.search(part) for part in layer.split(".")):
        return "denylist"
    return None


def quantizable(
    qtype, ctx, layer: str, shape: tuple[int, ...], named: tuple[str, ...] = ()
) -> str | None:
    """Why this layer keeps its precision, or None to go ahead.

    `named` holds the patterns of the rule that chose this layer, empty when
    `default` or a catch-all did. Physical limits apply to every layer: a
    rotation needs a whole number of blocks, and no configuration can make that
    untrue. The taste rules above only apply to layers the config did not name,
    and the denylist needs the rule to name the word that fired.
    """
    if len(shape) != 2:
        return "not-2d"
    if not qtype.supports_shape(shape[0], shape[1], ctx):
        return "shape"
    why = rejected(layer, shape)
    if why is None or not named:
        return why
    if why == "denylist" and not overrides_deny(layer, named):
        return why
    if (
        why in ("not-in-indexed-block", "small-N")
        and any(DENY.search(part) for part in layer.split("."))
        and not overrides_deny(layer, named)
    ):
        return "denylist"
    return None
