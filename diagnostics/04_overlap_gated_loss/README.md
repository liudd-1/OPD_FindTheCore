# 04 · Overlap-Gated Loss (O²PD)

Adapts overlap-gated on-policy distillation on a reliable prefix:

- **Where**: only the leading `PREFIX_RATIO` of each response enters the loss (default `0.2`); the kept loss is divided by that ratio.
- **How**: per-token α comes from teacher–student top-k overlap. With `OVERLAP_SWITCH=True`, tokens below the batch-median overlap use reset support (teacher top-k, forward-leaning); tokens at/above the median use intersection support (reverse-leaning).

Loss mode: `alpha_kl_topk`. Disable the gate with `OVERLAP_SWITCH=False` while keeping the same loss.

## Launch

```bash
bash diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh
```

### Key hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `DISTILLATION_LOSS_MODE` | `alpha_kl_topk` | O²PD loss |
| `DISTILLATION_TOPK` | `16` | Top-k width (O²PD recipe) |
| `PREFIX_RATIO` | `0.2` | Reliable-prefix fraction |
| `OVERLAP_SWITCH` | `True` | Median-overlap support switch |
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Student |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Teacher |
| `TRAIN_FILE` | DAPO-Math-17K parquet | Training data |
| `NGPUS_PER_NODE` + `TEACHER_WORLD_SIZE` | `8` + `8` | 16 Ascend NPUs |

## Code map

- `verl/trainer/distillation/opd_extensions.py` — α-divergence, overlap supports, prefix mask
- `verl/trainer/distillation/fsdp/losses.py` — `compute_alpha_kl_topk`
- `verl/workers/config/distillation.py` — `prefix_ratio`, `overlap_switch`
