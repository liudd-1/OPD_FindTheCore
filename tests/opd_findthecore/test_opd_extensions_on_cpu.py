import torch

from verl.trainer.distillation.opd_extensions import (
    apply_prefix_ratio_mask,
    compute_intersection_reverse_kl,
    js_divergence_from_log_probs,
    normalize_loss_by_prefix_ratio,
    reverse_kl_on_support,
)
from verl.trainer.distillation.diagnostics.grad_diag import MOPDGradientDiagnoser
import torch.nn as nn


def test_prefix_mask_and_norm():
    mask = torch.ones(2, 10)
    kept = apply_prefix_ratio_mask(mask, 0.5)
    assert kept[0].sum().item() == 5
    loss = torch.tensor(2.0)
    assert abs(normalize_loss_by_prefix_ratio(loss, 0.5).item() - 4.0) < 1e-6


def test_reverse_kl_nonnegative_when_identical():
    logp = torch.log_softmax(torch.randn(4, 8), dim=-1)
    kld = reverse_kl_on_support(logp, logp)
    assert torch.allclose(kld, torch.zeros_like(kld), atol=1e-5)


def test_js_symmetric():
    a = torch.log_softmax(torch.randn(3, 5), dim=-1)
    b = torch.log_softmax(torch.randn(3, 5), dim=-1)
    assert torch.allclose(js_divergence_from_log_probs(a, b), js_divergence_from_log_probs(b, a), atol=1e-5)


def test_intersection_reverse_kl_shape():
    B, T, V, K = 2, 6, 50, 8
    logits = torch.randn(B, T, V)
    teacher_ids = torch.randint(0, V, (B, T, K))
    teacher_logp = torch.log_softmax(torch.randn(B, T, K), dim=-1)
    out = compute_intersection_reverse_kl(logits, teacher_logp, teacher_ids, topk=K)
    assert out["distillation_losses"].shape == (B, T)


def test_grad_diag_matrix():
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
        losses[d] = {"kl": (y ** 2).mean() * (1 + 0.01 * i), "policy": (y.sin() ** 2).mean()}
    diag = MOPDGradientDiagnoser(every=1, output_dir="/tmp/opd_grad_diag_test")
    summary = diag.run(step=1, model=model, domain_losses=losses)
    assert summary is not None
    assert len(summary["names"]) == 8
    assert len(summary["cosine_matrix"]) == 8
