#!/usr/bin/env python3
"""Offline helper: build an 8-group cosine matrix from synthetic per-domain losses."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn


def _load_grad_diag():
    root = Path(__file__).resolve().parents[2]
    path = root / "verl" / "trainer" / "distillation" / "diagnostics" / "grad_diag.py"
    spec = importlib.util.spec_from_file_location("opd_grad_diag", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class Tiny(nn.Module):
    def __init__(self, n=128):
        super().__init__()
        self.fc = nn.Linear(n, n)

    def forward(self, x):
        return self.fc(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=50)
    ap.add_argument("--output-dir", default="outputs/grad_diag")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gd = _load_grad_diag()
    torch.manual_seed(args.seed)
    model = Tiny()
    x = torch.randn(16, 128)
    domains = ("math", "code", "if", "science")
    domain_losses = {}
    for i, d in enumerate(domains):
        y = model(x + 0.05 * i)
        kl = (y**2).mean() * (1.0 + 0.1 * i)
        policy = (y.tanh() ** 2).mean() * (1.0 + 0.05 * i)
        domain_losses[d] = {"kl": kl, "policy": policy}

    diag = gd.MOPDGradientDiagnoser(every=1, output_dir=args.output_dir)
    summary = diag.run(step=args.step, model=model, domain_losses=domain_losses)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("step", "intra_domain_cosine_mean", "inter_domain_cosine_mean", "norms")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
