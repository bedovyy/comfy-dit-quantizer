"""The CLI's name lists must match the registries that own the implementations.

`catalog` exists so `--help` works without torch. The cost of that split is a
second place that knows the policy names, so these tests make drift a failure
instead of a help text that quietly omits a format.
"""
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from ditquant import catalog  # noqa: E402
from ditquant.config import DTYPES as CONFIG_DTYPES  # noqa: E402
from ditquant.ptq.algo import names as algorithm_names  # noqa: E402
from ditquant.quant_type import names as type_names  # noqa: E402
from ditquant.quant_type.base import SCALES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_policies_match_the_registry():
    assert set(catalog.POLICIES) | set(catalog.RESERVED) == set(type_names())


def test_reserved_names_refuse_to_run():
    """A name in RESERVED that quietly quantized would be worse than a missing one."""
    from ditquant.quant_type import QuantContext, get
    from ditquant.quant_type.base import UnsupportedError

    for name in catalog.RESERVED:
        with pytest.raises(UnsupportedError):
            get(name).check(QuantContext())


def test_producible_names_are_not_reserved():
    assert not set(catalog.POLICIES) & set(catalog.RESERVED)


def test_algorithms_match_the_registry():
    # rtn is not registered: it is the absence of an algorithm.
    assert set(catalog.ALGORITHMS) == set(algorithm_names()) | {"rtn"}


def test_scales_match_the_registry():
    assert tuple(catalog.SCALES) == tuple(SCALES)


def test_dtypes_match_the_config_mapping():
    assert set(catalog.DTYPES) == set(CONFIG_DTYPES)


def test_importing_the_cli_does_not_pull_in_torch():
    """--help is what someone reads before installing anything."""
    code = "import sys, ditquant.cli; assert 'torch' not in sys.modules, 'torch was imported'"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_help_prints_every_policy_count():
    """The list is truncated on purpose; the count has to be right."""
    out = subprocess.run([sys.executable, str(ROOT / "quantize.py"), "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert f"({len(catalog.POLICIES)} total)" in out.stdout
