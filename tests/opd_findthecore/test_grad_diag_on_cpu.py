"""CPU unit tests for MOPD gradient diagnosis helpers."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn


def test_cosine_identical_and_orthogonal(grad_diag):
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([1.0, 0.0, 0.0])
    c = torch.tensor([0.0, 1.0, 0.0])
    assert abs(grad_diag.cosine(a, b) - 1.0) < 1e-5
    assert abs(grad_diag.cosine(a, c)) < 1e-5
    assert grad_diag.cosine(torch.zeros(0), a) == 0.0


def test_retention_rate_no_clip_and_zero(grad_diag):
    v = torch.tensor([3.0, 4.0])
    assert abs(grad_diag.retention_rate(v, v) - 1.0) < 1e-6
    clipped = v * 0.2
    assert abs(grad_diag.retention_rate(v, clipped) - 0.2) < 1e-5
    assert grad_diag.retention_rate(torch.zeros(3), torch.zeros(3)) == 1.0


def test_flatten_grads_with_and_without_grad(grad_diag):
    p1 = nn.Parameter(torch.randn(2, 2))
    p2 = nn.Parameter(torch.randn(3))
    p1.grad = torch.ones_like(p1)
    flat = grad_diag._flatten_grads([p1, p2])
    assert flat.numel() == 4 + 3
    assert torch.allclose(flat[:4], torch.ones(4))
    assert torch.allclose(flat[4:], torch.zeros(3))
    assert grad_diag._flatten_grads([]).numel() == 0


def test_all_reduce_vector_noop_without_dist(grad_diag):
    v = torch.tensor([1.0, 2.0])
    out = grad_diag.all_reduce_vector(v.clone())
    assert torch.equal(out, v)


def test_build_cosine_matrix_and_summarize(grad_diag):
    g1 = grad_diag.GradGroup("math/kl", "math", "kl", torch.tensor([1.0, 0.0]))
    g2 = grad_diag.GradGroup("math/policy", "math", "policy", torch.tensor([1.0, 0.0]))
    g3 = grad_diag.GradGroup("code/kl", "code", "kl", torch.tensor([0.0, 1.0]))
    mat = grad_diag.build_cosine_matrix([g1, g2, g3])
    assert abs(mat[0][1] - 1.0) < 1e-5
    assert abs(mat[0][2]) < 1e-5
    summary = grad_diag.summarize_groups([g1, g2, g3], clip_norm=1.0)
    assert summary["names"] == ["math/kl", "math/policy", "code/kl"]
    assert summary["intra_domain_cosine_mean"] > 0.9
    assert abs(summary["inter_domain_cosine_mean"]) < 0.1
    assert "math/kl" in summary["norms"]
    assert "math/kl" in summary["retention"]


def test_summarize_groups_empty_pairs(grad_diag):
    g1 = grad_diag.GradGroup("math/kl", "math", "kl", torch.tensor([1.0, 2.0]))
    summary = grad_diag.summarize_groups([g1], clip_norm=0.1)
    assert summary["intra_domain_cosine_mean"] == 0.0
    assert summary["inter_domain_cosine_mean"] == 0.0
    assert 0.0 < summary["retention"]["math/kl"] <= 1.0


def test_diagnoser_should_run_gate(grad_diag, tmp_path: Path):
    diag = grad_diag.MOPDGradientDiagnoser(every=50, output_dir=tmp_path / "gate")
    assert not diag.should_run(0)
    assert not diag.should_run(49)
    assert diag.should_run(50)
    assert not diag.should_run(51)
    diag0 = grad_diag.MOPDGradientDiagnoser(every=0, output_dir=tmp_path / "gate0")
    assert not diag0.should_run(10)


def test_grad_diag_matrix_eight_groups(grad_diag, tmp_path: Path):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)

        def forward(self, x):
            return self.fc(x)

    model = M()
    x = torch.randn(8, 16)
    losses = {}
    for i, d in enumerate(("math", "code", "if", "science")):
        y = model(x)
        losses[d] = {"kl": (y**2).mean() * (1 + 0.01 * i), "policy": (y.sin() ** 2).mean()}
    diag = grad_diag.MOPDGradientDiagnoser(every=50, output_dir=tmp_path)
    assert diag.run(step=1, model=model, domain_losses=losses) is None
    summary = diag.run(step=50, model=model, domain_losses=losses)
    assert summary is not None
    assert len(summary["names"]) == 8
    assert len(summary["cosine_matrix"]) == 8
    json_path = tmp_path / "grad_diag_step_000050.json"
    matrix_path = tmp_path / "grad_diag_step_000050.matrix.txt"
    assert json_path.exists()
    assert matrix_path.exists()
    payload = json.loads(json_path.read_text())
    assert payload["step"] == 50
    assert len(payload["names"]) == 8


def test_grad_diag_skips_missing_domain_and_kind(grad_diag, tmp_path: Path):
    model = nn.Linear(4, 4)
    x = torch.randn(2, 4)
    y = model(x)
    losses = {"math": {"kl": (y**2).mean()}}
    diag = grad_diag.MOPDGradientDiagnoser(every=1, domains=("math", "code"), output_dir=tmp_path / "partial")
    summary = diag.run(step=1, model=model, domain_losses=losses)
    assert summary is not None
    assert summary["names"] == ["math/kl"]
