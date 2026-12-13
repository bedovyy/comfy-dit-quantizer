"""Algorithm registry: name -> implementation.

`pipeline._quantize` asks for a name and gets an object with `prepare`/`run`.
Adding an algorithm is one class and one entry here; nothing in the format layer
changes as long as it drives `quantize_block`.
"""
from __future__ import annotations

import inspect
from typing import Any

from .base import Algorithm
from .gptaq import GPTAQ
from .gptq import GPTQ
from .ldlq import LDLQ

_REGISTRY: dict[str, type[Algorithm]] = {
    GPTQ.name: GPTQ,
    LDLQ.name: LDLQ,
    GPTAQ.name: GPTAQ,
}


def names() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def get(name: str, **options: Any) -> Algorithm:
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown algorithm {name!r} (known: {', '.join(names())})") from None
    # Options are shared across algorithms, so hand each one only the knobs it
    # declares instead of making every constructor accept every option.
    allowed = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in options.items() if k in allowed})


__all__ = ["Algorithm", "GPTAQ", "GPTQ", "LDLQ", "get", "names"]
