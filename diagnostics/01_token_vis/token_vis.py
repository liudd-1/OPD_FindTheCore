#!/usr/bin/env python3
"""Visualize the top-K KL tokens in a student rollout with entropy overlay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def per_token_kl(student_logp: torch.Tensor, teacher_logp: torch.Tensor) -> torch.Tensor:
    return student_logp - teacher_logp


def plot_sequence(
    tokens: list[str],
    kl: np.ndarray,
    entropy: np.ndarray,
    top_idx: np.ndarray,
    out_path: Path,
    title: str,
):
    positions = np.arange(len(tokens))
    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax1.plot(positions, kl, color="#1f4e79", linewidth=1.6, label="token KL (log π − log ν)")
    ax1.scatter(top_idx, kl[top_idx], color="#c0392b", zorder=3, s=48, label="top-KL tokens")
    for i in top_idx:
        ax1.annotate(
            tokens[i],
            (positions[i], kl[i]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
            rotation=35,
        )
    ax1.set_xlabel("relative position in response")
    ax1.set_ylabel("KL contribution")
    ax1.set_title(title)

    ax2 = ax1.twinx()
    ax2.plot(positions, entropy, color="#2e7d32", linewidth=1.2, alpha=0.75, label="student entropy")
    ax2.set_ylabel("entropy")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def score_rollout(
    student,
    teacher,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    device: str,
):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    gen = student.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=1.0,
        return_dict_in_generate=True,
        output_scores=True,
    )
    seq = gen.sequences[0]
    prompt_len = inputs["input_ids"].shape[-1]
    response_ids = seq[prompt_len:]
    if response_ids.numel() == 0:
        raise RuntimeError("empty response")

    full = seq.unsqueeze(0)
    s_out = student(full)
    t_out = teacher(full)
    s_logits = s_out.logits[0, prompt_len - 1 : -1]
    t_logits = t_out.logits[0, prompt_len - 1 : -1]
    s_logp = F.log_softmax(s_logits.float(), dim=-1)
    t_logp = F.log_softmax(t_logits.float(), dim=-1)
    token_logp_s = s_logp.gather(-1, response_ids.unsqueeze(-1)).squeeze(-1)
    token_logp_t = t_logp.gather(-1, response_ids.unsqueeze(-1)).squeeze(-1)
    kl = per_token_kl(token_logp_s, token_logp_t).cpu().numpy()
    entropy = (-(s_logp.exp() * s_logp).sum(dim=-1)).cpu().numpy()
    tokens = [tokenizer.decode([int(i)]) for i in response_ids.tolist()]
    return tokens, kl, entropy, response_ids.tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--teacher-model", default="Qwen/Qwen3-8B")
    p.add_argument("--prompt", default="Solve: If 2x + 3 = 11, what is x? Put the answer after the step-by-step solution.")
    p.add_argument("--prompt-file", default="")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-kl", type=int, default=10)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--output-dir", default="outputs/token_vis")
    args = p.parse_args()

    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    student = AutoModelForCausalLM.from_pretrained(args.student_model, torch_dtype=dtype, trust_remote_code=True).to(args.device).eval()
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_model, torch_dtype=dtype, trust_remote_code=True).to(args.device).eval()

    tokens, kl, entropy, ids = score_rollout(
        student, teacher, tokenizer, prompt, args.max_new_tokens, args.temperature, args.device
    )
    top_idx = np.argsort(-np.abs(kl))[: args.top_kl]
    top_idx.sort()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "rank": int(r + 1),
            "position": int(i),
            "rel_position": float(i / max(len(tokens) - 1, 1)),
            "token": tokens[i],
            "token_id": int(ids[i]),
            "kl": float(kl[i]),
            "entropy": float(entropy[i]),
        }
        for r, i in enumerate(np.argsort(-np.abs(kl))[: args.top_kl])
    ]
    (out_dir / "top_kl_tokens.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
    plot_sequence(
        tokens,
        kl,
        entropy,
        top_idx,
        out_dir / "token_vis.png",
        title=f"Top-{args.top_kl} |KL| tokens with entropy overlay",
    )
    print(json.dumps({"num_tokens": len(tokens), "top": records, "figure": str(out_dir / "token_vis.png")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
