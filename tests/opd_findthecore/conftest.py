"""Lightweight import shims so OPD CPU UTs do not need full verl/runtime deps."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _ensure_stub(name: str, **attrs):
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


def _load_file_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Stub heavy optional deps before any verl / diagnostic import.
_ensure_stub("ray")
_transformers = _ensure_stub("transformers")
_transformers.AutoModelForCausalLM = object
_transformers.AutoTokenizer = object

# Minimal verl package tree so diagnostics can `from verl.trainer... import`.
_ensure_stub("verl")
_ensure_stub("verl.trainer")
_ensure_stub("verl.trainer.distillation")
_ensure_stub("verl.trainer.distillation.diagnostics")

_OPD = _load_file_module(
    "verl.trainer.distillation.opd_extensions",
    ROOT / "verl" / "trainer" / "distillation" / "opd_extensions.py",
)
_GRAD = _load_file_module(
    "verl.trainer.distillation.diagnostics.grad_diag",
    ROOT / "verl" / "trainer" / "distillation" / "diagnostics" / "grad_diag.py",
)


@pytest.fixture(scope="session")
def opd_extensions():
    return _OPD


@pytest.fixture(scope="session")
def grad_diag():
    return _GRAD
