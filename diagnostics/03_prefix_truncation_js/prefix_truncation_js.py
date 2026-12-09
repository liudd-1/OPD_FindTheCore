#!/usr/bin/env python3
"""Prefix truncation loss probe + JS divergence impact analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from verl.trainer.distillation.opd_extensions import (
    apply_prefix_ratio_mask,
    js_divergence_from_log_probs,
    normalize_loss_by_prefix_ratio,
    reverse_kl_on_support,
)


@torch.no_grad()
def rollout(student, tokenizer, prompt, max_new_tokens, temperature, device):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    out = student.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=1.0)
    return inputs["input_ids"], out


@torch.no_grad()
def analyze_one(student, teacher, tokenizer, prompt, prefix_ratio, topk, max_new_tokens, temperature, device):
    prompt_ids, full = rollout(student, tokenizer, prompt, max_new_tokens, temperature, device)
    prompt_len = prompt_ids.shape[-1]
    resp_len = full.shape[-1] - prompt_len
    if resp_len <= 0:
        return None

    s_logits = student(full).logits[0, prompt_len - 1 : -1]
    t_logits = teacher(full).logits[0, prompt_len - 1 : -1]
    s_log = F.log_softmax(s_logits.float(), dim=-1)
    t_log = F.log_softmax(t_logits.float(), dim=-1)

    s_top = torch.topk(s_log, k=topk, dim=-1)
    # Teacher values on student top-k ids
    t_on_s = t_log.gather(-1, s_top.indices)
    token_loss = reverse_kl_on_support(s_top.values, t_on_s)

    response_mask = torch.ones(1, resp_len, device=device)
    kept_mask = apply_prefix_ratio_mask(response_mask, prefix_ratio)[0]
    kept = token_loss * kept_mask
    denom = kept_mask.sum().clamp_min(1.0)
    raw_mean = kept.sum() / denom
    norm_mean = normalize_loss_by_prefix_ratio(raw_mean, prefix_ratio)

    # JS: teacher predictive shift from full context vs prefix-only context
    cut = max(1, int(np.ceil(resp_len * prefix_ratio)))
    prefix_full = full[:, : prompt_len + cut]
    # Teacher next-token distribution at the cut position under prefix vs full response context
    # Compare teacher distribution at position cut-1 under prefix-only vs under full history up to cut
    # (identical by construction) — instead compare student-prefix conditioning vs teacher on same ids:
    # JS between teacher and student on top-k at the cut boundary, and mean JS over prefix / suffix.
    t_top = torch.topk(t_log, k=topk, dim=-1)
    s_on_t = s_log.gather(-1, t_top.indices)
    js_all = js_divergence_from_log_probs(t_top.values, s_on_t)
    js_prefix = (js_all * kept_mask).sum() / denom
    suffix_mask = 1.0 - kept_mask
    suffix_denom = suffix_mask.sum().clamp_min(1.0)
    js_suffix = (js_all * suffix_mask).sum() / suffix_denom

    # Target logP: teacher logprob of student-sampled tokens (sign of influence)
    resp_ids = full[0, prompt_len:]
    target_logp = t_log.gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)
    target_prefix = (target_logp * kept_mask).sum() / denom
    target_suffix = (target_logp * suffix_mask).sum() / suffix_denom
    influence = float((target_prefix - target_suffix).item())
    sign = "positive" if influence >= 0 else "negative"

    return {
        "resp_len": resp_len,
        "prefix_ratio": prefix_ratio,
        "kept_tokens": int(kept_mask.sum().item()),
        "loss_raw_mean": float(raw_mean.item()),
        "loss_normalized": float(norm_mean.item()),
        "js_prefix": float(js_prefix.item()),
        "js_suffix": float(js_suffix.item()),
        "js_delta_prefix_minus_suffix": float((js_prefix - js_suffix).item()),
        "target_logp_prefix": float(target_prefix.item()),
        "target_logp_suffix": float(target_suffix.item()),
        "prefix_influence": influence,
        "prefix_influence_sign": sign,
        "token_loss": token_loss.cpu().numpy(),
        "kept_mask": kept_mask.cpu().numpy(),
        "js_all": js_all.cpu().numpy(),
    }


def plot_case(result: dict, out_path: Path):
    pos = np.arange(result["resp_len"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(pos, result["token_loss"], color="#1f4e79", label="per-token reverse KL")
    axes[0].axvline(result["kept_tokens"] - 0.5, color="#c0392b", linestyle="--", label="prefix cut")
    axes[0].legend()
    axes[0].set_ylabel("loss")
    axes[1].plot(pos, result["js_all"], color="#2e7d32", label="JS(teacher, student)")
    axes[1].axvline(result["kept_tokens"] - 0.5, color="#c0392b", linestyle="--")
    axes[1].legend()
    axes[1].set_xlabel("relative position")
    axes[1].set_ylabel("JS")
    fig.suptitle(
        f"prefix_ratio={result['prefix_ratio']}  "
        f"norm_loss={result['loss_normalized']:.4f}  "
        f"influence={result['prefix_influence_sign']}"
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--teacher-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--prompt", default="Compute 17 * 19. Show brief reasoning and the final answer.")
    ap.add_argument("--prefix-ratio", type=float, default=0.50)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--output-dir", default="outputs/prefix_truncation_js")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    student = AutoModelForCausalLM.from_pretrained(args.student_model, torch_dtype=dtype, trust_remote_code=True).to(args.device).eval()
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_model, torch_dtype=dtype, trust_remote_code=True).to(args.device).eval()

    result = analyze_one(
        student,
        teacher,
        tokenizer,
        args.prompt,
        args.prefix_ratio,
        args.topk,
        args.max_new_tokens,
        args.temperature,
        args.device,
    )
    if result is None:
        raise SystemExit("empty response")

    out_dir = Path(args.output_dir)
    serializable = {k: v for k, v in result.items() if k not in {"token_loss", "kept_mask", "js_all"}}
    (out_dir / "summary.json").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(serializable, indent=2))
    plot_case(result, out_dir / "prefix_truncation_js.png")
    print(json.dumps(serializable, indent=2))


if __name__ == "__main__":
    main()
