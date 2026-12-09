#!/usr/bin/env python3
"""No-train natural reward gap: teacher vs student on the same prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_prompts(df: pd.DataFrame, limit: int) -> list[str]:
    col = "prompt" if "prompt" in df.columns else df.columns[0]
    prompts = []
    for raw in df[col].tolist():
        if isinstance(raw, str):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                prompts.append(raw)
            else:
                if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                    prompts.append(obj[0].get("content", str(obj)))
                else:
                    prompts.append(str(obj))
        else:
            prompts.append(str(raw))
        if len(prompts) >= limit:
            break
    return prompts


@torch.no_grad()
def generate_and_score(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float, device: str):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=1.0,
    )
    response = tokenizer.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
    # Dense proxy reward: mean logprob of the model's own continuation under itself.
    full = out
    logits = model(full).logits[0, inputs["input_ids"].shape[-1] - 1 : -1]
    logp = torch.log_softmax(logits.float(), dim=-1)
    token_ids = full[0, inputs["input_ids"].shape[-1] :]
    token_lp = logp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    return response, float(token_lp.mean().item()), int(token_ids.numel())


def plot_stats(diffs: np.ndarray, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(diffs, bins=30, color="#1f4e79", alpha=0.85)
    axes[0].axvline(diffs.mean(), color="#c0392b", linestyle="--", label=f"mean={diffs.mean():.4f}")
    axes[0].set_title("Teacher − Student mean-logprob reward")
    axes[0].set_xlabel("Δ reward")
    axes[0].legend()
    order = np.argsort(diffs)
    axes[1].plot(diffs[order], color="#2e7d32")
    axes[1].set_title("Sorted Δ reward")
    axes[1].set_xlabel("prompt index (sorted)")
    axes[1].set_ylabel("Δ reward")
    fig.tight_layout()
    fig.savefig(out_dir / "natural_reward_diff.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--teacher-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--num-prompts", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--output-dir", default="outputs/natural_reward_diff")
    args = ap.parse_args()

    df = pd.read_parquet(args.train_file)
    prompts = extract_prompts(df, args.num_prompts)
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True)
    student = AutoModelForCausalLM.from_pretrained(args.student_model, torch_dtype=dtype, trust_remote_code=True).to(args.device).eval()
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_model, torch_dtype=dtype, trust_remote_code=True).to(args.device).eval()

    rows = []
    for i, prompt in enumerate(prompts):
        s_text, s_rew, s_len = generate_and_score(student, tokenizer, prompt, args.max_new_tokens, args.temperature, args.device)
        t_text, t_rew, t_len = generate_and_score(teacher, tokenizer, prompt, args.max_new_tokens, args.temperature, args.device)
        rows.append(
            {
                "index": i,
                "student_reward": s_rew,
                "teacher_reward": t_rew,
                "delta": t_rew - s_rew,
                "student_len": s_len,
                "teacher_len": t_len,
                "student_preview": s_text[:240],
                "teacher_preview": t_text[:240],
            }
        )
        print(f"[{i+1}/{len(prompts)}] Δ={t_rew - s_rew:.4f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "per_prompt.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    diffs = np.array([r["delta"] for r in rows], dtype=np.float64)
    summary = {
        "n": len(diffs),
        "mean_delta": float(diffs.mean()),
        "std_delta": float(diffs.std()),
        "median_delta": float(np.median(diffs)),
        "p10": float(np.percentile(diffs, 10)),
        "p90": float(np.percentile(diffs, 90)),
        "frac_teacher_higher": float((diffs > 0).mean()),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_stats(diffs, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
