#!/usr/bin/env python3
"""Entry point kept at the repo root for compatibility."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ditquant.cuda_env import configure_cuda_allocator  # noqa: E402

configure_cuda_allocator()

from ditquant.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
