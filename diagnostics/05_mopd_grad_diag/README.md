# 05 · MOPD Loss (KL + Policy) + Read-only Gradient Diagnosis

MiMo-v2 / Open-MOPD style multi-teacher on-policy distillation:

- Distillation signal: top-64 reverse KL (`reverse_kl_topk`) optionally applied as a **policy-gradient** reward (`USE_POLICY_GRADIENT=True`)
- Read-only diagnosis every `GRAD_DIAG_EVERY` steps: from one parameter snapshot, extract **8 gradient groups** (4 domains × {KL, Policy}), then log intra-/inter-domain cosine matrices, L2 norms, and clip retention rates
- Distributed all-reduce follows the training loss reduction; **optimizer state and weights are not updated by the probe**

## Launch

```bash
GRAD_DIAG_EVERY=50 bash diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh
```

### Key hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `DISTILLATION_LOSS_MODE` | `reverse_kl_topk` | Top-k reverse KL |
| `DISTILLATION_TOPK` | `64` | Top-k width |
| `USE_POLICY_GRADIENT` | `True` | PG OPD (KL as advantage) |
| `GRAD_DIAG_EVERY` | `50` | Diagnosis cadence (`0` disables) |
| `MATH_TEACHER` / `CODE_TEACHER` / `IF_TEACHER` / `SCIENCE_TEACHER` | `Qwen/Qwen3-8B` | Per-domain teachers |
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Shared student |
| `TEACHER_WORLD_SIZE` | `8` | Teacher NPU pool (with student 8 → 16) |

## Outputs

Under `$OPD_OUTPUT_ROOT/<experiment>/` and `outputs/grad_diag/`:

- `grad_diag_step_<step>.json` — cosine matrix, norms, retention
- `grad_diag_step_<step>.matrix.txt` — printable matrix log

## Code map

- `verl/trainer/distillation/diagnostics/grad_diag.py` — `MOPDGradientDiagnoser`
- `diagnostics/05_mopd_grad_diag/grad_diag_hook.py` — offline matrix helper
