"""Kept so existing imports keep working; the code lives in `algo/gptq.py`."""
from .algo.gptq import GPTQ, _inverse, _loop, gptq  # noqa: F401

__all__ = ["GPTQ", "gptq"]
