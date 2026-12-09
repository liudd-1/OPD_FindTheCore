"""CPU unit tests for OPD_FindTheCore core extensions (prefix / KL / O²PD / JS)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F


def test_prefix_mask_and_norm(opd_extensions):
    mask = torch.ones(2, 10)
    kept = opd_extensions.apply_prefix_ratio_mask(mask, 0.5)
    assert kept[0].sum().item() == 5
    loss = torch.tensor(2.0)
    assert abs(opd_extensions.normalize_loss_by_prefix_ratio(loss, 0.5).item() - 4.0) < 1e-6


def test_prefix_mask_respects_variable_lengths(opd_extensions):
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float32)
    kept = opd_extensions.apply_prefix_ratio_mask(mask, 0.5)
    assert kept[0].tolist() == [1, 1, 0, 0, 0, 0]
    assert kept[1].sum().item() == 3


def test_prefix_mask_ratio_one_keeps_all_valid(opd_extensions):
    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.float32)
    kept = opd_extensions.apply_prefix_ratio_mask(mask, 1.0)
    assert torch.equal(kept, mask)


def test_prefix_mask_invalid_ratio_raises(opd_extensions):
    mask = torch.ones(1, 4)
    with pytest.raises(ValueError, match="prefix_ratio"):
        opd_extensions.apply_prefix_ratio_mask(mask, 0.0)
    with pytest.raises(ValueError, match="prefix_ratio"):
        opd_extensions.apply_prefix_ratio_mask(mask, 1.5)
    with pytest.raises(ValueError, match="prefix_ratio"):
        opd_extensions.normalize_loss_by_prefix_ratio(torch.tensor(1.0), -0.1)


def test_prefix_mask_rejects_nested(opd_extensions):
    nt = torch.nested.nested_tensor([torch.ones(3), torch.ones(4)])
    with pytest.raises(ValueError, match="Nested"):
        opd_extensions.apply_prefix_ratio_mask(nt, 0.5)


def test_renormalize_log_probs_sums_to_one(opd_extensions):
    logp = torch.randn(2, 5)
    renorm = opd_extensions.renormalize_log_probs(logp)
    assert torch.allclose(renorm.exp().sum(dim=-1), torch.ones(2), atol=1e-5)


def test_reverse_kl_nonnegative_when_identical(opd_extensions):
    logp = torch.log_softmax(torch.randn(4, 8), dim=-1)
    kld = opd_extensions.reverse_kl_on_support(logp, logp)
    assert torch.allclose(kld, torch.zeros_like(kld), atol=1e-5)


def test_reverse_kl_nonnegative_for_distinct(opd_extensions):
    a = torch.log_softmax(torch.randn(3, 6), dim=-1)
    b = torch.log_softmax(torch.randn(3, 6), dim=-1)
    kld = opd_extensions.reverse_kl_on_support(a, b)
    assert torch.all(kld >= -1e-5)


def test_forward_kl_zero_when_identical(opd_extensions):
    logp = torch.log_softmax(torch.randn(2, 7), dim=-1)
    assert torch.allclose(opd_extensions.forward_kl_on_support(logp, logp), torch.zeros(2), atol=1e-5)


def test_alpha_divergence_endpoints(opd_extensions):
    s = torch.log_softmax(torch.randn(4, 5), dim=-1)
    t = torch.log_softmax(torch.randn(4, 5), dim=-1)
    rev = opd_extensions.reverse_kl_on_support(s, t)
    fwd = opd_extensions.forward_kl_on_support(s, t)
    a1 = opd_extensions.alpha_divergence_on_support(s, t, torch.ones(4))
    a0 = opd_extensions.alpha_divergence_on_support(s, t, torch.zeros(4))
    assert torch.allclose(a1, rev, atol=1e-5)
    assert torch.allclose(a0, fwd, atol=1e-5)


def test_js_symmetric_and_nonnegative(opd_extensions):
    a = torch.log_softmax(torch.randn(3, 5), dim=-1)
    b = torch.log_softmax(torch.randn(3, 5), dim=-1)
    js_ab = opd_extensions.js_divergence_from_log_probs(a, b)
    js_ba = opd_extensions.js_divergence_from_log_probs(b, a)
    assert torch.allclose(js_ab, js_ba, atol=1e-5)
    assert torch.all(js_ab >= -1e-6)
    assert torch.allclose(opd_extensions.js_divergence_from_log_probs(a, a), torch.zeros(3), atol=1e-5)


def test_student_entropy_uniform_near_log_v(opd_extensions):
    v = 8
    logits = torch.zeros(2, 3, v)
    ent = opd_extensions.student_entropy_from_logits(logits)
    assert torch.allclose(ent, torch.full((2, 3), float(torch.log(torch.tensor(v)))), atol=1e-4)


def test_topk_overlap_ratio_full_and_none(opd_extensions):
    ids = torch.tensor([[[1, 2, 3, 4]]])
    assert opd_extensions.topk_overlap_ratio(ids, ids).item() == 1.0
    other = torch.tensor([[[5, 6, 7, 8]]])
    assert opd_extensions.topk_overlap_ratio(ids, other).item() == 0.0
    partial = torch.tensor([[[1, 2, 9, 10]]])
    assert abs(opd_extensions.topk_overlap_ratio(ids, partial).item() - 0.5) < 1e-6


def test_build_reset_and_intersection_supports_shapes(opd_extensions):
    B, T, K = 2, 3, 4
    teacher_ids = torch.randint(0, 20, (B, T, K))
    student_ids = teacher_ids.clone()
    student_ids[..., -1] = teacher_ids[..., -1] + 11
    teacher_logp = torch.log_softmax(torch.randn(B, T, K), dim=-1)
    student_logp = torch.log_softmax(torch.randn(B, T, K), dim=-1)
    use_inter = torch.tensor([[True, False, True], [False, True, False]])
    out_s, out_t = opd_extensions.build_reset_and_intersection_supports(
        teacher_ids, teacher_logp, student_ids, student_logp, use_inter
    )
    assert out_s.shape == (B, T, K)
    assert out_t.shape == (B, T, K)


def test_intersection_reverse_kl_shape_and_keys(opd_extensions):
    B, T, V, K = 2, 6, 50, 8
    logits = torch.randn(B, T, V)
    teacher_ids = torch.randint(0, V, (B, T, K))
    teacher_logp = torch.log_softmax(torch.randn(B, T, K), dim=-1)
    out = opd_extensions.compute_intersection_reverse_kl(logits, teacher_logp, teacher_ids, topk=K)
    assert out["distillation_losses"].shape == (B, T)
    assert out["student_mass"].shape == (B, T)
    assert out["teacher_mass"].shape == (B, T)
    assert out["overlap_count"].shape == (B, T)
    assert out["student_topk_ids"].shape == (B, T, K)
    assert torch.all(out["distillation_losses"] >= -1e-5)


def test_intersection_reverse_kl_identical_topk_near_zero(opd_extensions):
    B, T, V, K = 1, 4, 32, 4
    logits = torch.randn(B, T, V)
    logp = F.log_softmax(logits, dim=-1)
    top = torch.topk(logp, k=K, dim=-1)
    out = opd_extensions.compute_intersection_reverse_kl(
        logits, top.values, top.indices, topk=K, log_prob_min_clamp=None
    )
    assert torch.allclose(out["distillation_losses"], torch.zeros(B, T), atol=1e-4)


def test_alpha_kl_topk_with_and_without_overlap_switch(opd_extensions):
    B, T, V, K = 2, 5, 40, 6
    logits = torch.randn(B, T, V)
    teacher_ids = torch.randint(0, V, (B, T, K))
    teacher_logp = torch.log_softmax(torch.randn(B, T, K), dim=-1)
    out_sw = opd_extensions.compute_alpha_kl_topk(
        logits, teacher_logp, teacher_ids, topk=K, overlap_switch=True
    )
    out_nosw = opd_extensions.compute_alpha_kl_topk(
        logits, teacher_logp, teacher_ids, topk=K, overlap_switch=False
    )
    assert out_sw["distillation_losses"].shape == (B, T)
    assert out_sw["alpha"].shape == (B, T)
    assert out_sw["use_intersection"].shape == (B, T)
    assert torch.all(out_nosw["use_intersection"] == 1.0)
    assert set(out_sw) >= {
        "distillation_losses",
        "student_mass",
        "teacher_mass",
        "overlap_count",
        "alpha",
        "use_intersection",
        "student_topk_ids",
        "student_topk_log_probs",
    }


def test_alpha_kl_clamp_applied(opd_extensions):
    B, T, V, K = 1, 2, 16, 3
    logits = torch.randn(B, T, V) * 5
    teacher_ids = torch.randint(0, V, (B, T, K))
    teacher_logp = torch.full((B, T, K), -50.0)
    out = opd_extensions.compute_alpha_kl_topk(
        logits, teacher_logp, teacher_ids, topk=K, overlap_switch=False, log_prob_min_clamp=-10.0
    )
    assert torch.all(out["student_topk_log_probs"] >= -10.0 - 1e-5)
