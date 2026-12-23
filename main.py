#!/usr/bin/env python3
"""Unified entry point for comfy-dit-quantizer (`python main.py <command>`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ditquant.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
