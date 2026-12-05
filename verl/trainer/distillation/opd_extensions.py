# Copyright 2025 OPD_FindTheCore authors
# Licensed under the Apache License, Version 2.0

"""OPD_FindTheCore extensions: reverse-KL top-k, prefix masks, O²PD alpha-KL, JS probes."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def apply_prefix_ratio_mask(
    response_mask: torch.Tensor,
    prefix_ratio: float,
) -> torch.Tensor:
    """Keep the first ``prefix_ratio`` fraction of valid response tokens per row.

    Tokens beyond the cut receive zero weight. ``prefix_ratio`` must be in (0, 1].
    """
    if not 0.0 < prefix_ratio <= 1.0:
        raise ValueError(f"prefix_ratio must be in (0, 1], got {prefix_ratio}")
    mask = response_mask.clone()
    if mask.is_nested:
        raise ValueError("Nested response_mask is not supported for prefix truncation")
    lengths = mask.long().sum(dim=-1)
    cut = torch.ceil(lengths.float() * prefix_ratio).long().clamp_min(1)
    positions = torch.arange(mask.shape[-1], device=mask.device).unsqueeze(0)
    keep = positions < cut.unsqueeze(-1)
    return mask * keep.to(mask.dtype)


def normalize_loss_by_prefix_ratio(loss: torch.Tensor, prefix_ratio: float) -> torch.Tensor:
    """Rescale aggregated prefix loss so the kept span contributes unit weight."""
    if not 0.0 < prefix_ratio <= 1.0:
        raise ValueError(f"prefix_ratio must be in (0, 1], got {prefix_ratio}")
    return loss / prefix_ratio


def renormalize_log_probs(log_probs: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Renormalize a truncated log-prob support into a proper categorical."""
    probs = log_probs.float().exp().clamp_min(eps)
    probs = probs / probs.sum(dim=dim, keepdim=True).clamp_min(eps)
    return probs.log()


def reverse_kl_on_support(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor) -> torch.Tensor:
    """Renormalized reverse KL: KL(student || teacher) on a shared support."""
    log_q = renormalize_log_probs(student_log_probs)
    log_p = renormalize_log_probs(teacher_log_probs)
    q = log_q.exp()
    return (q * (log_q - log_p)).sum(dim=-1)


def forward_kl_on_support(student_log_probs: torch.Tensor, teacher_log_probs: torch.Tensor) -> torch.Tensor:
    """Renormalized forward KL: KL(teacher || student) on a shared support."""
    log_q = renormalize_log_probs(student_log_probs)
    log_p = renormalize_log_probs(teacher_log_probs)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1)


def alpha_divergence_on_support(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    alpha: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """α-divergence interpolating reverse (α→1) and forward (α→0) KL on a support.

    Uses the continuous family
        D_α(q||p) = (α * KL(q||p) + (1-α) * KL(p||q))
    with per-token ``alpha`` in [0, 1].
    """
    rev = reverse_kl_on_support(student_log_probs, teacher_log_probs)
    fwd = forward_kl_on_support(student_log_probs, teacher_log_probs)
    a = alpha.float().clamp(0.0, 1.0)
    return a * rev + (1.0 - a) * fwd


def topk_overlap_ratio(teacher_ids: torch.Tensor, student_ids: torch.Tensor) -> torch.Tensor:
    """|T ∩ S| / k for top-k id tensors shaped [..., k]."""
    k = teacher_ids.shape[-1]
    overlap = (teacher_ids.unsqueeze(-1) == student_ids.unsqueeze(-2)).any(dim=-1).sum(dim=-1)
    return overlap.float() / float(k)


def build_reset_and_intersection_supports(
    teacher_ids: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    student_ids: torch.Tensor,
    student_log_probs: torch.Tensor,
    use_intersection: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select support tokens for O²PD.

    ``use_intersection`` True → I = T∩S (support convergence).
    False → T (reset support on teacher top-k).
    Missing intersection slots are filled from teacher top-k so shapes stay [..., k].
    """
    # Intersection mask over teacher slots
    in_student = (teacher_ids.unsqueeze(-1) == student_ids.unsqueeze(-2)).any(dim=-1)
    # Gather student log-probs at teacher ids via matching
    # student_log_probs / student_ids are student's own top-k; map teacher ids into student values
    matched = teacher_ids.unsqueeze(-1) == student_ids.unsqueeze(-2)
    # [..., k_t, k_s] → pick first match
    student_at_teacher = torch.where(
        matched.any(dim=-1),
        (matched.float() * student_log_probs.unsqueeze(-2).expand_as(matched)).sum(dim=-1)
        / matched.float().sum(dim=-1).clamp_min(1.0),
        torch.full_like(teacher_log_probs, -20.0),
    )
    # For intersection mode, zero-out non-overlap teacher slots with a tiny mass sink via clamp
    inter_teacher_log = torch.where(in_student, teacher_log_probs, torch.full_like(teacher_log_probs, -30.0))
    inter_student_log = torch.where(in_student, student_at_teacher, torch.full_like(student_at_teacher, -30.0))
    use = use_intersection
    while use.ndim < teacher_log_probs.ndim:
        use = use.unsqueeze(-1)
    use = use.expand_as(teacher_log_probs)
    out_t = torch.where(use, inter_teacher_log, teacher_log_probs)
    out_s = torch.where(use, inter_student_log, student_at_teacher)
    return out_s, out_t


def js_divergence_from_log_probs(log_p: torch.Tensor, log_q: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Jensen–Shannon divergence between two categorical log-prob tensors."""
    log_p = renormalize_log_probs(log_p, dim=dim)
    log_q = renormalize_log_probs(log_q, dim=dim)
    p = log_p.exp()
    q = log_q.exp()
    m = 0.5 * (p + q)
    log_m = m.clamp_min(1e-12).log()
    kl_pm = (p * (log_p - log_m)).sum(dim=dim)
    kl_qm = (q * (log_q - log_m)).sum(dim=dim)
    return 0.5 * kl_pm + 0.5 * kl_qm


def student_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Token-wise entropy H[softmax(logits)]."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    p = log_p.exp()
    return -(p * log_p).sum(dim=-1)


def compute_intersection_reverse_kl(
    student_logits: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    topk: int,
    log_prob_min_clamp: Optional[float] = -10.0,
) -> dict[str, torch.Tensor]:
    """Reverse KL on the teacher∩student top-k intersection with renormalization.

    This is the default ``reverse_kl_topk`` path used by OPD_FindTheCore: it consumes
    the standard teacher top-k payload and student logits, matching the intersection
    formulation used in recent MOPD gradient analyses.
    """
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    student_topk = torch.topk(student_log_probs, k=topk, dim=-1)
    student_ids = student_topk.indices
    student_vals = student_topk.values

    if log_prob_min_clamp is not None:
        teacher_topk_log_probs = teacher_topk_log_probs.clamp_min(log_prob_min_clamp)
        student_vals = student_vals.clamp_min(log_prob_min_clamp)

    # Align teacher values onto student top-k slots where ids match; else very small.
    match = student_ids.unsqueeze(-1) == teacher_topk_ids.unsqueeze(-2)
    teacher_on_student = torch.where(
        match.any(dim=-1),
        (match.float() * teacher_topk_log_probs.unsqueeze(-2).expand_as(match)).sum(dim=-1)
        / match.float().sum(dim=-1).clamp_min(1.0),
        torch.full_like(student_vals, -30.0),
    )
    overlap_mask = match.any(dim=-1)
    # Keep only intersection positions; empty intersection → zero loss
    inter_student = torch.where(overlap_mask, student_vals, torch.full_like(student_vals, -30.0))
    inter_teacher = torch.where(overlap_mask, teacher_on_student, torch.full_like(teacher_on_student, -30.0))
    has_inter = overlap_mask.any(dim=-1)
    losses = reverse_kl_on_support(inter_student, inter_teacher)
    losses = torch.where(has_inter, losses, torch.zeros_like(losses))

    student_mass = student_vals.exp().sum(dim=-1)
    teacher_mass = teacher_topk_log_probs.exp().sum(dim=-1)
    overlap_count = overlap_mask.sum(dim=-1)
    return {
        "distillation_losses": losses,
        "student_mass": student_mass,
        "teacher_mass": teacher_mass,
        "overlap_count": overlap_count,
        "student_topk_ids": student_ids,
        "student_topk_log_probs": student_vals,
    }


def compute_alpha_kl_topk(
    student_logits: torch.Tensor,
    teacher_topk_log_probs: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    topk: int,
    overlap_switch: bool = True,
    log_prob_min_clamp: Optional[float] = -10.0,
) -> dict[str, torch.Tensor]:
    """O²PD overlap-gated α-divergence on top-k supports.

    α is the per-token top-k overlap ratio. When ``overlap_switch`` is enabled, tokens
    below the batch median overlap use teacher-top-k reset support (forward-leaning);
    tokens at/above the median use the intersection support (reverse-leaning).
    """
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    student_topk = torch.topk(student_log_probs, k=topk, dim=-1)
    student_ids = student_topk.indices
    student_vals = student_topk.values
    if log_prob_min_clamp is not None:
        teacher_topk_log_probs = teacher_topk_log_probs.clamp_min(log_prob_min_clamp)
        student_vals = student_vals.clamp_min(log_prob_min_clamp)

    overlap = topk_overlap_ratio(teacher_topk_ids, student_ids)
    alpha = overlap.clamp(0.0, 1.0)
    if overlap_switch:
        flat = alpha.reshape(-1)
        median = flat.median()
        use_intersection = alpha >= median
    else:
        use_intersection = torch.ones_like(alpha, dtype=torch.bool)

    student_support, teacher_support = build_reset_and_intersection_supports(
        teacher_ids=teacher_topk_ids,
        teacher_log_probs=teacher_topk_log_probs,
        student_ids=student_ids,
        student_log_probs=student_vals,
        use_intersection=use_intersection,
    )
    losses = alpha_divergence_on_support(student_support, teacher_support, alpha)
    return {
        "distillation_losses": losses,
        "student_mass": student_vals.exp().sum(dim=-1),
        "teacher_mass": teacher_topk_log_probs.exp().sum(dim=-1),
        "overlap_count": (overlap * topk),
        "alpha": alpha,
        "use_intersection": use_intersection.float(),
        "student_topk_ids": student_ids,
        "student_topk_log_probs": student_vals,
    }
