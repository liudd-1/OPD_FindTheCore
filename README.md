# OPD_FindTheCore

**OPD_FindTheCore** is a problem-localization toolkit for **On-Policy Distillation (OPD)** and **Multi-teacher On-Policy Distillation (MOPD)**, built on [verl](README.verl.md).

The goal is not only to train a student against a teacher, but to **locate where and why distillation succeeds or fails**: which tokens dominate the KL signal, how large the natural teacher–student reward gap is before any update, whether early tokens are worth optimizing, how overlap should gate the loss support, and how multi-domain KL / Policy gradients interact inside one shared student.

Upstream verl documentation is preserved in [`README.verl.md`](README.verl.md).

## Default training recipe

| Knob | Value |
|------|-------|
| Student | `Qwen/Qwen3-1.7B` |
| Teacher | `Qwen/Qwen3-8B` |
| Default loss | `reverse_kl_topk` (top-64 reverse KL, intersection-renormalized) |
| Devices | 16 Ascend NPUs (8 student FSDP + 8 teacher pool) |
| Data | DAPO-Math-17K |
| Max response length | 4096 |
| Max prompt length | 1536 |
| Batch | train 64 / mini-batch 16 / micro-batch 4 per NPU |
| Optimizer | AdamW, lr `2e-6`, weight decay `0.01`, grad clip `1.0` |
| Rollout | `n=1`, temperature `1.0`, bfloat16 |

Shared environment defaults: [`configs/opd_findthecore/common.env`](configs/opd_findthecore/common.env).  
Baseline Ascend launcher: [`examples/opd_findthecore/run_opd_ascend.sh`](examples/opd_findthecore/run_opd_ascend.sh).

## What each diagnostic is for

Use the five tools as a localization ladder:

1. **Token visualization** — find the response positions where student/teacher disagreement is largest, and whether those positions are also high-entropy.
2. **Natural reward gap** — measure the pre-training behavioral gap with frozen weights (no optimizer step).
3. **Prefix truncation + JS** — test whether supervising only an early fraction of the trajectory is enough, and whether that prefix helps or hurts teacher agreement.
4. **Overlap-gated O²PD** — train with a reliable-prefix mask and an overlap-conditioned support switch between forward-leaning and reverse-leaning divergences.
5. **MOPD + gradient diagnosis** — train with KL and Policy-gradient style distillation, then inspect 8 domain×head gradient groups without changing the update.

## Diagnostic index

| # | Capability | Detailed README | Launch script |
|---|------------|-----------------|---------------|
| 01 | Per-rollout top-KL token localization with entropy overlay | [`diagnostics/01_token_vis/README.md`](diagnostics/01_token_vis/README.md) | [`diagnostics/01_token_vis/run_token_vis_ascend.sh`](diagnostics/01_token_vis/run_token_vis_ascend.sh) |
| 02 | Frozen teacher–student natural reward difference and statistics | [`diagnostics/02_natural_reward_diff/README.md`](diagnostics/02_natural_reward_diff/README.md) | [`diagnostics/02_natural_reward_diff/run_natural_reward_diff_ascend.sh`](diagnostics/02_natural_reward_diff/run_natural_reward_diff_ascend.sh) |
| 03 | Prefix truncation, loss renormalization, JS divergence, influence sign | [`diagnostics/03_prefix_truncation_js/README.md`](diagnostics/03_prefix_truncation_js/README.md) | [`diagnostics/03_prefix_truncation_js/run_prefix_truncation_js_ascend.sh`](diagnostics/03_prefix_truncation_js/run_prefix_truncation_js_ascend.sh) |
| 04 | Overlap-gated α-KL (O²PD) with reliable-prefix optimization | [`diagnostics/04_overlap_gated_loss/README.md`](diagnostics/04_overlap_gated_loss/README.md) | [`diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh`](diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh) |
| 05 | MOPD KL+Policy training and read-only 8-group gradient diagnosis | [`diagnostics/05_mopd_grad_diag/README.md`](diagnostics/05_mopd_grad_diag/README.md) | [`diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh`](diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh) |

A short directory pointer also lives in [`diagnostics/README.md`](diagnostics/README.md).

## Method summaries

### 01 · Token visualization

Student generates a rollout; both student and teacher score the same sequence. The tool ranks tokens by absolute reverse-KL contribution, prints the top-K offenders, and plots:

- relative position in the response
- per-token KL value
- decoded token text
- student next-token entropy on the same axis

Use this when you need a concrete answer to “which tokens are driving the distillation signal?”

### 02 · Natural reward difference

Both models stay frozen. On DAPO prompts they each generate their own continuations. Each continuation is scored by its **own** mean token log-probability as a dense natural-reward proxy. The tool reports teacher − student gaps with histograms and percentile summaries.

Use this before training to quantify capability / confidence mismatch without confounding optimizer dynamics.

### 03 · Prefix truncation + JS divergence

A student rollout is cut at `PREFIX_RATIO` (e.g. `0.50`). Tokens after the cut are loss-masked; the kept loss is divided by the same ratio so the prefix retains unit weight. Jensen–Shannon divergence measures how differently teacher and student predict on prefix vs suffix; teacher target log-probability decides whether the prefix influence is positive or negative.

Use this to decide whether early-token supervision is sufficient and whether the prefix is actually helpful.

### 04 · Overlap-gated O²PD loss

Training-time adaptation of overlap-gated on-policy distillation on a reliable prefix:

- **Where**: optimize only the leading fraction of each response (`prefix_ratio`, default `0.2`).
- **How**: map teacher–student top-k overlap into α; below the batch-median overlap use reset support (forward-leaning); at/above the median use intersection support (reverse-leaning).

Loss mode: `alpha_kl_topk`. The overlap switch is independently toggleable.

### 05 · MOPD (KL + Policy) + gradient diagnosis

Multi-teacher / multi-domain distillation with top-64 reverse KL, optionally applied as a policy-gradient advantage. Periodically, from one frozen parameter snapshot, the diagnoser extracts **8 gradient groups** (4 domains × {KL, Policy}), reduces them like the training loss, and logs:

- intra-domain and inter-domain cosine similarity
- gradient L2 norms
- clip retention rates

The probe is read-only: it does not change optimizer state or parameter updates.

## Quick start

```bash
# 1) Prepare DAPO-Math-17K parquet
bash scripts/prepare_dapo17k.sh

# 2) Baseline OPD training (top-64 reverse KL, 16 NPUs)
bash examples/opd_findthecore/run_opd_ascend.sh

# 3) Run any diagnostic
bash diagnostics/01_token_vis/run_token_vis_ascend.sh
bash diagnostics/02_natural_reward_diff/run_natural_reward_diff_ascend.sh
PREFIX_RATIO=0.50 bash diagnostics/03_prefix_truncation_js/run_prefix_truncation_js_ascend.sh
bash diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh
GRAD_DIAG_EVERY=50 bash diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh
```

Every script hyperparameter can be overridden by environment variables (`STUDENT_MODEL`, `TEACHER_MODEL`, `PREFIX_RATIO`, `DISTILLATION_TOPK`, `OVERLAP_SWITCH`, `GRAD_DIAG_EVERY`, …).

## Repository layout

```
OPD_FindTheCore/
├── README.md                                 # this master index
├── README.verl.md                            # upstream verl README
├── configs/opd_findthecore/common.env        # shared Ascend / model / data defaults
├── diagnostics/
│   ├── README.md
│   ├── 01_token_vis/
│   ├── 02_natural_reward_diff/
│   ├── 03_prefix_truncation_js/
│   ├── 04_overlap_gated_loss/
│   └── 05_mopd_grad_diag/
├── examples/opd_findthecore/                 # baseline Ascend training entrypoints
├── scripts/prepare_dapo17k.sh
└── verl/                                     # framework + OPD_FindTheCore extensions
    └── trainer/distillation/
        ├── opd_extensions.py
        ├── fsdp/losses.py                    # reverse_kl_topk, alpha_kl_topk
        └── diagnostics/grad_diag.py
```

## Loss modes added in this fork

| `loss_mode` | Role |
|-------------|------|
| `reverse_kl_topk` | Intersection-renormalized reverse KL over student/teacher top-k (default, `topk=64`) |
| `alpha_kl_topk` | Overlap-gated α-divergence with optional median support switch (O²PD) |

Prefix truncation for any distillation mode:

```text
distillation.distillation_loss.prefix_ratio=0.50
```

## Tests

Core OPD/MOPD CPU unit tests cover the five diagnostic capabilities plus FSDP
`reverse_kl_topk` / `alpha_kl_topk` wiring (`tests/opd_findthecore/`):

```bash
PYTHONPATH=. pytest tests/opd_findthecore -q \
  --cov=verl.trainer.distillation.opd_extensions \
  --cov=verl.trainer.distillation.diagnostics.grad_diag \
  --cov=diagnostics \
  --cov-report=term-missing
```

Typical coverage on core modules is ≥95% (overall suite target ≥70%).
Diagnostic `04_overlap_gated_loss` is exercised through `compute_alpha_kl_topk`
unit tests (launch scripts are Ascend integration entrypoints).

Offline gradient-matrix smoke check:

```bash
python3 diagnostics/05_mopd_grad_diag/grad_diag_hook.py --step 1 --output-dir outputs/grad_diag
```
