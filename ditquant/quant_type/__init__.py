"""Quant type registry. Adding a format = drop a module in this package."""
from __future__ import annotations

import importlib
import pkgutil

from .base import (  # noqa: F401
    ALGORITHMS,
    SCALES,
    QuantContext,
    QuantType,
    UnsupportedError,
    by_format,
    get,
    names,
    register,
)

for _mod in pkgutil.iter_modules(__path__):
    if _mod.name != "base":
        importlib.import_module(f"{__name__}.{_mod.name}")

__all__ = [
    "ALGORITHMS",
    "SCALES",
    "QuantContext",
    "QuantType",
    "UnsupportedError",
    "by_format",
    "get",
    "names",
    "register",
]
