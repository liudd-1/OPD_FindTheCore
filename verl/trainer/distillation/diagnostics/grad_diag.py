# Copyright 2025 OPD_FindTheCore authors
# Licensed under the Apache License, Version 2.0

"""Read-only 4-domain KL/Policy gradient diagnosis for MOPD.

Extracts eight gradient groups (4 domains × {KL, Policy}) from a frozen
parameter snapshot, then logs intra-/inter-domain cosine, L2 norms, and
retention rates. Distributed reductions follow the same token-normalization
conventions as the training loss. Gradients are discarded afterwards — the
optimizer state and parameter updates are never modified.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

DEFAULT_DOMAINS = ("math", "code", "if", "science")


@dataclass
class GradGroup:
    name: str
    domain: str
    kind: str  # "kl" | "policy"
    vector: torch.Tensor


def _flatten_grads(params: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    chunks = []
    for p in params:
        if p.grad is None:
            chunks.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            chunks.append(p.grad.detach().float().reshape(-1))
    if not chunks:
        return torch.zeros(0, dtype=torch.float32)
    return torch.cat(chunks)


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    if a.numel() == 0 or b.numel() == 0:
        return 0.0
    return float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), eps=eps).item())


def retention_rate(raw: torch.Tensor, clipped: torch.Tensor, eps: float = 1e-12) -> float:
    n_raw = float(raw.norm().item())
    n_clip = float(clipped.norm().item())
    if n_raw < eps:
        return 1.0
    return n_clip / n_raw


@torch.no_grad()
def all_reduce_vector(vec: torch.Tensor, group=None) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM, group=group)
    return vec


def build_cosine_matrix(groups: list[GradGroup]) -> list[list[float]]:
    n = len(groups)
    mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            mat[i][j] = cosine(groups[i].vector, groups[j].vector)
    return mat


def summarize_groups(groups: list[GradGroup], clip_norm: float = 1.0) -> dict:
    names = [g.name for g in groups]
    cos_mat = build_cosine_matrix(groups)
    norms = {g.name: float(g.vector.norm().item()) for g in groups}
    retention = {}
    for g in groups:
        n = g.vector.norm().clamp_min(1e-12)
        scale = min(1.0, clip_norm / float(n.item()))
        clipped = g.vector * scale
        retention[g.name] = retention_rate(g.vector, clipped)

    intra = []
    inter = []
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups):
            if i >= j:
                continue
            val = cos_mat[i][j]
            if gi.domain == gj.domain:
                intra.append(val)
            else:
                inter.append(val)

    return {
        "names": names,
        "cosine_matrix": cos_mat,
        "norms": norms,
        "retention": retention,
        "intra_domain_cosine_mean": float(sum(intra) / len(intra)) if intra else 0.0,
        "inter_domain_cosine_mean": float(sum(inter) / len(inter)) if inter else 0.0,
    }


class MOPDGradientDiagnoser:
    """Periodic read-only gradient probe for KL and Policy heads per domain."""

    def __init__(
        self,
        every: int = 50,
        domains: tuple[str, ...] = DEFAULT_DOMAINS,
        output_dir: str | Path = "outputs/grad_diag",
        clip_norm: float = 1.0,
    ):
        self.every = int(every)
        self.domains = tuple(domains)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.clip_norm = clip_norm

    def should_run(self, step: int) -> bool:
        return self.every > 0 and step > 0 and step % self.every == 0

    def run(
        self,
        step: int,
        model: torch.nn.Module,
        domain_losses: dict[str, dict[str, torch.Tensor]],
        dp_group=None,
    ) -> Optional[dict]:
        """domain_losses[domain] = {"kl": scalar_loss, "policy": scalar_loss}."""
        if not self.should_run(step):
            return None

        params = [p for p in model.parameters() if p.requires_grad]
        groups: list[GradGroup] = []
        for domain in self.domains:
            if domain not in domain_losses:
                continue
            for kind in ("kl", "policy"):
                loss = domain_losses[domain].get(kind)
                if loss is None:
                    continue
                model.zero_grad(set_to_none=True)
                loss.backward(retain_graph=True)
                vec = _flatten_grads(params)
                vec = all_reduce_vector(vec, group=dp_group)
                groups.append(GradGroup(name=f"{domain}/{kind}", domain=domain, kind=kind, vector=vec.cpu()))

        model.zero_grad(set_to_none=True)
        summary = summarize_groups(groups, clip_norm=self.clip_norm)
        summary["step"] = step
        out = self.output_dir / f"grad_diag_step_{step:06d}.json"
        out.write_text(json.dumps(summary, indent=2))
        logger.info(
            "MOPD grad-diag step=%s intra=%.4f inter=%.4f path=%s",
            step,
            summary["intra_domain_cosine_mean"],
            summary["inter_domain_cosine_mean"],
            out,
        )
        # Human-readable matrix log
        header = " ".join(f"{n:>14s}" for n in summary["names"])
        lines = [f"cosine matrix @ step {step}", f"{'':14s} {header}"]
        for i, name in enumerate(summary["names"]):
            row = " ".join(f"{summary['cosine_matrix'][i][j]:14.4f}" for j in range(len(summary["names"])))
            lines.append(f"{name:14s} {row}")
        matrix_path = self.output_dir / f"grad_diag_step_{step:06d}.matrix.txt"
        matrix_path.write_text("\n".join(lines) + "\n")
        logger.info("\n".join(lines))
        return summary
