# 04 · Overlap-Gated Loss (O²PD)

[Back to master index](../../README.md)

## Motivation

Standard OPD chooses one divergence and one token support for the whole run. O²PD (Overlap-Gated On-Policy Distillation on a Reliable Prefix) makes two structured choices instead:

1. **Where to optimize** — only a reliable early fraction of each student response enters the loss.
2. **How to optimize** — the local teacher–student top-k overlap decides which support / divergence regime to use.

Low overlap means the two models propose different candidate sets; forcing reverse KL on a bad shared support is brittle. High overlap means the candidates already agree; reverse-leaning updates can refine the common support. O²PD switches between these regimes with an overlap gate.

This directory is the **training adaptation** of that idea on Ascend, with an explicit on/off switch for the gate.

## Method

### Reliable prefix (“Where”)

For each response, only the leading fraction \(\ell=\) `PREFIX_RATIO` (default `0.2`) contributes to the distillation loss. Later tokens are still sampled by the student (so the trajectory remains on-policy), but they are masked out of the objective. The kept loss is divided by \(\ell\) so the prefix retains unit weight.

### Overlap-gated α-divergence (“How”)

At each supervised position:

- \(T\): teacher top-k token set  
- \(S\): student top-k token set  
- \(I = T\cap S\): intersection  
- overlap ratio \(\alpha = |I|/k\)

`α` is used as a continuous interpolation weight between forward-leaning and reverse-leaning divergences on a chosen support.

With `OVERLAP_SWITCH=True` (default):

| Condition | Support regime | Intuition |
|-----------|----------------|-----------|
| overlap **below** batch-median | **Reset support** on teacher top-k \(T\) (forward-leaning) | Models disagree; stay closer to matching the teacher’s preferred candidates |
| overlap **at/above** batch-median | **Support convergence** on intersection \(I\) (reverse-leaning) | Candidates already align; refine the shared support like reverse KL |

With `OVERLAP_SWITCH=False`, the same `alpha_kl_topk` loss still runs, but without the median support switch (α still modulates forward/reverse mixture on the constructed support).

Loss mode name in verl:

```text
distillation.distillation_loss.loss_mode=alpha_kl_topk
```

## Why this is useful for localization / training

- Isolates whether gains come from **prefix-only supervision** vs full-sequence supervision.
- Isolates whether gains come from the **overlap switch** vs a fixed reverse-KL top-k baseline.
- Makes low-overlap positions explicit instead of silently mixing incompatible candidate sets.

Recommended ablations:

1. baseline: `reverse_kl_topk`, `prefix_ratio=1.0`
2. prefix only: `reverse_kl_topk`, `prefix_ratio=0.2`
3. full O²PD: `alpha_kl_topk`, `prefix_ratio=0.2`, `OVERLAP_SWITCH=True`
4. α without switch: `alpha_kl_topk`, `prefix_ratio=0.2`, `OVERLAP_SWITCH=False`

## Default recipe for this launcher

Aligned with the O²PD reference setup, adapted to this repository’s student/teacher pair:

| Knob | Value |
|------|-------|
| Student | `Qwen/Qwen3-1.7B` |
| Teacher | `Qwen/Qwen3-8B` |
| Loss | `alpha_kl_topk` |
| Top-k | `16` (O²PD default; override with `DISTILLATION_TOPK`) |
| Prefix fraction | `0.2` |
| Overlap switch | enabled |
| Data | DAPO-Math-17K |
| Response length | 4096 |
| Devices | 16 Ascend NPUs |

## Launch

```bash
bash diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh
```

Disable the gate but keep α-KL + prefix:

```bash
OVERLAP_SWITCH=False bash diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh
```

Compare against baseline reverse KL without O²PD:

```bash
DISTILLATION_LOSS_MODE=reverse_kl_topk DISTILLATION_TOPK=64 PREFIX_RATIO=1.0 \
  bash examples/opd_findthecore/run_opd_ascend.sh
```

## Hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `DISTILLATION_LOSS_MODE` | `alpha_kl_topk` | O²PD loss mode |
| `DISTILLATION_TOPK` | `16` | Top-k width for overlap / support construction |
| `PREFIX_RATIO` | `0.2` | Reliable-prefix fraction; also renormalizes kept loss |
| `OVERLAP_SWITCH` | `True` | Median-overlap support switch |
| `USE_POLICY_GRADIENT` | `False` | Direct (GKD-style) backprop through the distributional loss |
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Student |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Teacher |
| `TRAIN_FILE` | DAPO-Math-17K parquet | Training data |
| `TOTAL_TRAINING_STEPS` | `200` | Schedule |
| `NGPUS_PER_NODE` / `TEACHER_WORLD_SIZE` | `8` / `8` | 16 Ascend NPUs total |

## Code map

| Path | Role |
|------|------|
| `verl/trainer/distillation/opd_extensions.py` | Prefix mask, α-divergence, overlap supports |
| `verl/trainer/distillation/fsdp/losses.py` | `compute_alpha_kl_topk` FSDP path |
| `verl/trainer/distillation/losses.py` | Registers `alpha_kl_topk`; applies prefix renormalization |
| `verl/workers/config/distillation.py` | `prefix_ratio`, `overlap_switch` config fields |
| `examples/opd_findthecore/run_opd_ascend.sh` | Shared Ascend training launcher used by this script |

## Related diagnostics

- Use [03 · Prefix Truncation + JS](../03_prefix_truncation_js/README.md) to justify the prefix fraction before training.
- Use [01 · Token Visualization](../01_token_vis/README.md) after O²PD steps to see whether peak-KL tokens moved into the early span.
