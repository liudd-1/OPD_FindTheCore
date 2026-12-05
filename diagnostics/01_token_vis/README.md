# 01 · Token Visualization (`token_vis`)

[Back to master index](../../README.md)

## Motivation

On-policy distillation compresses a dense per-token teacher signal into one scalar loss. When training looks unstable, plateaus early, or only improves a subset of behaviors, the first practical question is:

> **Which tokens inside a student rollout carry the largest teacher–student disagreement?**

`token_vis` answers that question for a single natural rollout. It does not update weights. It generates with the student, scores the same sequence with both student and teacher, ranks tokens by absolute reverse-KL contribution, and visualizes those tokens together with student entropy.

This is a **localization** tool: it turns an opaque sequence-level KL into an inspectable map of position, token identity, KL magnitude, and uncertainty.

## What the tool does

1. Build a chat-formatted prompt (thinking disabled).
2. Sample a response from the **student** (`temperature` configurable, default `1.0`).
3. Run a teacher forward and a student forward over the full `(prompt + response)` sequence.
4. At every response position \(t\), compute:
   - reverse-KL style contribution  
     \(\mathrm{KL}_t = \log \pi_{\mathrm{student}}(y_t\mid s_t) - \log \nu_{\mathrm{teacher}}(y_t\mid s_t)\)
   - student next-token entropy  
     \(H_t = -\sum_v \pi(v\mid s_t)\log \pi(v\mid s_t)\)
5. Rank positions by \(|\mathrm{KL}_t|\) and keep the top-`TOP_KL` tokens (default 10).
6. Emit:
   - a JSON table with position, relative position, decoded token, token id, KL, entropy
   - a dual-axis figure: KL curve + annotated top tokens + entropy overlay

## How to read the figure

The plot is a sequence view of one rollout:

| Visual element | Meaning |
|----------------|---------|
| X-axis | Relative position inside the response (0 = first generated token) |
| Blue curve | Per-token KL contribution |
| Red markers / labels | Top-|KL| tokens and their decoded text |
| Green curve (right axis) | Student entropy at the same positions |

Typical patterns:

- **Early spike + high entropy**: the student is uncertain at the start of reasoning; distillation pressure concentrates on planning tokens.
- **Late spike on answer tokens**: disagreement is concentrated on the final answer / format tokens.
- **High KL but low entropy**: the student is confidently wrong relative to the teacher — often more dangerous than high-entropy disagreement.
- **Scattered mid-sequence spikes**: local syntax / notation mismatches rather than a global trajectory mismatch.

## When to use it

- Before long training runs, to sanity-check whether KL mass sits on meaningful tokens.
- After a failed or flat run, to see whether the loss was dominated by EOS, punctuation, or true reasoning tokens.
- When comparing loss variants (`k1` vs `reverse_kl_topk` vs `alpha_kl_topk`), to see whether the peak tokens move.

## Launch

```bash
bash diagnostics/01_token_vis/run_token_vis_ascend.sh
```

Optional prompt file:

```bash
PROMPT_FILE=/abs/path/to/prompt.txt TOP_KL=10 bash diagnostics/01_token_vis/run_token_vis_ascend.sh
```

## Hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Student checkpoint or Hugging Face id |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Teacher checkpoint or Hugging Face id |
| `TOP_KL` | `10` | Number of largest-\|KL\| tokens to print and annotate |
| `MAX_NEW_TOKENS` | `512` | Generation length for this probe |
| `ROLLOUT_TEMPERATURE` | `1.0` | Student sampling temperature |
| `TOKEN_VIS_DEVICE` | `npu:0` | Device used by both models |
| `OUTPUT_DIR` | `$OPD_OUTPUT_ROOT/token_vis` | Destination for JSON + PNG |
| `PROMPT_FILE` | empty | If set, read the prompt from this file |

## Outputs

| File | Contents |
|------|----------|
| `top_kl_tokens.json` | Ranked records: `rank`, `position`, `rel_position`, `token`, `token_id`, `kl`, `entropy` |
| `token_vis.png` | Dual-axis sequence visualization |

## Implementation notes

- Entry point: `diagnostics/01_token_vis/token_vis.py`
- Chat template uses `enable_thinking=False` to match the training recipe.
- Both models are evaluated in `bfloat16` by default.
- This probe scores the **sampled token only** (Monte Carlo style), which matches PG-style reverse-KL estimators; it is complementary to top-k distributional losses used in training.
