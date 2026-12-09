"""CPU tests for FSDP reverse_kl_topk / alpha_kl_topk wiring into OPD extensions."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]


def _load_fsdp_losses():
    ulysses = types.ModuleType("verl.workers.engine.fsdp.utils.ulysses")
    ulysses.get_ulysses_sequence_parallel_world_size = lambda: 1
    ulysses.slice_input_tensor = lambda x, dim=1: x
    sys.modules["verl.workers"] = types.ModuleType("verl.workers")
    sys.modules["verl.workers.engine"] = types.ModuleType("verl.workers.engine")
    sys.modules["verl.workers.engine.fsdp"] = types.ModuleType("verl.workers.engine.fsdp")
    sys.modules["verl.workers.engine.fsdp.utils"] = types.ModuleType("verl.workers.engine.fsdp.utils")
    sys.modules["verl.workers.engine.fsdp.utils.ulysses"] = ulysses

    tail = types.ModuleType("verl.trainer.distillation.tail_kl")
    tail.compute_tail_bucket_kl = lambda **kwargs: torch.zeros_like(kwargs["student_topk_mass"])
    sys.modules["verl.trainer.distillation.tail_kl"] = tail

    cfg = types.ModuleType("verl.workers.config")
    cfg.DistillationConfig = object
    cfg.DistillationLossConfig = object
    sys.modules["verl.workers.config"] = cfg

    # Ensure OPD extensions are importable under package path.
    if "verl.trainer.distillation.opd_extensions" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "verl.trainer.distillation.opd_extensions",
            ROOT / "verl" / "trainer" / "distillation" / "opd_extensions.py",
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

    pkg = types.ModuleType("verl.trainer.distillation.fsdp")
    sys.modules["verl.trainer.distillation.fsdp"] = pkg
    path = ROOT / "verl" / "trainer" / "distillation" / "fsdp" / "losses.py"
    name = "verl.trainer.distillation.fsdp.losses"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _nested_topk(T: int, K: int, V: int):
    offsets = torch.tensor([0, T], dtype=torch.int64)
    logp = torch.log_softmax(torch.randn(T, K), dim=-1)
    ids = torch.randint(0, V, (T, K))
    nt_logp = torch.nested.nested_tensor_from_jagged(logp, offsets)
    nt_ids = torch.nested.nested_tensor_from_jagged(ids, offsets)
    return nt_logp, nt_ids


def test_fsdp_reverse_and_alpha_kl_topk_shapes():
    fsdp_losses = _load_fsdp_losses()
    B, T, V, K = 1, 5, 40, 6
    logits = torch.randn(B, T, V)
    nt_logp, nt_ids = _nested_topk(T, K, V)
    config = SimpleNamespace(
        distillation_loss=SimpleNamespace(
            topk=K,
            log_prob_min_clamp=-10.0,
            overlap_switch=True,
            tail_mass_eps=1e-6,
            use_chunked_topk=False,
        )
    )
    rev = fsdp_losses.compute_reverse_kl_topk(logits, nt_logp, nt_ids, config, data_format="bshd")
    alpha = fsdp_losses.compute_alpha_kl_topk(logits, nt_logp, nt_ids, config, data_format="bshd")
    assert rev["distillation_losses"].shape == (B, T)
    assert alpha["distillation_losses"].shape == (B, T)
    assert "alpha" in alpha


def test_fsdp_reverse_kl_requires_student_logits():
    fsdp_losses = _load_fsdp_losses()
    T, V, K = 3, 16, 4
    nt_logp, nt_ids = _nested_topk(T, K, V)
    config = SimpleNamespace(distillation_loss=SimpleNamespace(topk=K, log_prob_min_clamp=None, overlap_switch=False))
    try:
        fsdp_losses.compute_reverse_kl_topk(None, nt_logp, nt_ids, config, data_format="bshd")
        raised = False
    except ValueError as e:
        raised = "student_logits" in str(e)
    assert raised
