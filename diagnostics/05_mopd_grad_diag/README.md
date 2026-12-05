# 05 · MOPD Loss (KL + Policy) + Read-only Gradient Diagnosis

[Back to master index](../../README.md)

## Motivation

Multi-teacher On-Policy Distillation (MOPD), as used in MiMo-v2 style recipes, consolidates several domain specialists into one student. The student samples on-policy rollouts; each example is routed to a domain teacher; the student is updated with a distillation signal that can be realized as:

- a **distributional KL objective** (here: top-64 reverse KL on the teacher∩student intersection), and/or
- a **policy-gradient objective** that treats a reverse-KL estimator as token advantage

Even when the scalar loss looks healthy, domain capabilities can still be imbalanced because gradients from different domains and different heads (KL vs Policy) may:

- cancel each other (low / negative cosine)
- differ wildly in norm (one domain dominates the step)
- be mostly destroyed by clipping (low retention)

This tool therefore pairs MOPD training with a **read-only gradient diagnoser** that periodically extracts eight gradient groups from one parameter snapshot and logs their geometry **without changing the training update**.

## Training objective

### Default loss

```text
distillation.distillation_loss.loss_mode=reverse_kl_topk
distillation.distillation_loss.topk=64
distillation.distillation_loss.use_policy_gradient=True
```

- `reverse_kl_topk`: intersection-renormalized reverse KL using student/teacher top-k candidates available from the standard teacher payload + student logits.
- `use_policy_gradient=True`: apply the distillation signal in PG-OPD style (negative distillation as advantage / reward), matching the KL+Policy combination requested for MOPD diagnosis.

Set `USE_POLICY_GRADIENT=False` if you want the same top-64 reverse KL as a direct supervised (GKD-style) loss instead.

### Multi-teacher routing

When domain parquet files exist under `$OPD_DATA_ROOT/mopd-domains/{code,if,science}/` (plus math/DAPO), the launcher starts four teachers routed by `data_source`:

- math / code / if / science

If those domain files are absent, the launcher **falls back** to single-teacher OPD on DAPO-Math-17K while still enabling gradient diagnosis cadence. This keeps the entrypoint runnable in a math-only setup.

## Gradient diagnosis (read-only)

### What is extracted

At step \(t\) where `t % GRAD_DIAG_EVERY == 0`, from the **same parameter snapshot**:

| Group | Meaning |
|-------|---------|
| `math/kl` | Gradient of the KL distillation head on math-domain tokens |
| `math/policy` | Gradient of the Policy / PG head on math-domain tokens |
| `code/kl`, `code/policy` | Same for code |
| `if/kl`, `if/policy` | Same for instruction following |
| `science/kl`, `science/policy` | Same for science |

That is **4 domains × 2 heads = 8 gradient vectors**.

### What is logged

For the eight flattened gradient vectors:

1. **Pairwise cosine matrix** — direction alignment between every pair of groups.
2. **Intra-domain cosine mean** — average cosine between KL and Policy heads inside the same domain.
3. **Inter-domain cosine mean** — average cosine across different domains.
4. **L2 norms** — relative strength of each group before the optimizer step.
5. **Retention rates** — fraction of gradient norm kept after a unit global-norm clip proxy; low retention means that group is mostly discarded by clipping scale.

Distributed all-reduce follows the same reduction spirit as training loss aggregation. After logging, gradients are cleared. **Adam moments and parameters are not modified by the probe.**

### How to read the matrices

| Pattern | Implication |
|---------|-------------|
| High inter-domain cosine | Domains push parameters in similar directions; capability conflict is small at this snapshot |
| Near-zero / negative inter-domain cosine | Domains fight; expect imbalanced retention of skills |
| KL vs Policy cosine low inside a domain | The two heads disagree even on the same data; combining them may dilute the update |
| One domain norm ≫ others | That domain dominates the step unless averaging / sampling rebalances it |
| Low retention | Clipping erases most of that group’s signal |

## Offline smoke check

Without launching full training, you can synthesize an 8-group matrix:

```bash
python3 diagnostics/05_mopd_grad_diag/grad_diag_hook.py --step 1 --output-dir outputs/grad_diag
```

## Launch

Single entrypoint (auto multi-teacher if domain data exists, else single-teacher fallback):

```bash
GRAD_DIAG_EVERY=50 bash diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh
```

Force / inspect the multi-teacher path directly:

```bash
bash diagnostics/05_mopd_grad_diag/run_mopd_multiteacher_ascend.sh
```

## Hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `DISTILLATION_LOSS_MODE` | `reverse_kl_topk` | Top-k reverse KL |
| `DISTILLATION_TOPK` | `64` | Top-k width |
| `USE_POLICY_GRADIENT` | `True` | Enable PG-style KL+Policy path |
| `GRAD_DIAG_EVERY` | `50` | Diagnosis interval in steps (`0` disables) |
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Shared student |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Default teacher weights |
| `MATH_TEACHER` / `CODE_TEACHER` / `IF_TEACHER` / `SCIENCE_TEACHER` | `$TEACHER_MODEL` | Per-domain teachers |
| `TEACHER_WORLD_SIZE` | `8` | Teacher NPU pool (with student 8 → 16 total) |
| `TOTAL_TRAINING_STEPS` | `200` | Schedule |
| `MAX_RESPONSE_LENGTH` | `4096` | Response cap |

## Outputs

Under `$OPD_OUTPUT_ROOT/<experiment>/` and/or `outputs/grad_diag/`:

| File | Contents |
|------|----------|
| `grad_diag_step_<step>.json` | Names, cosine matrix, norms, retention, intra/inter means |
| `grad_diag_step_<step>.matrix.txt` | Human-readable cosine matrix log |

Training checkpoints and console metrics are written by the standard verl trainer to `trainer.default_local_dir`.

## Code map

| Path | Role |
|------|------|
| `verl/trainer/distillation/diagnostics/grad_diag.py` | `MOPDGradientDiagnoser`, cosine / norm / retention utilities |
| `diagnostics/05_mopd_grad_diag/grad_diag_hook.py` | Offline 8-group matrix helper |
| `diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh` | Smart launcher (multi-teacher or fallback) |
| `diagnostics/05_mopd_grad_diag/run_mopd_multiteacher_ascend.sh` | Explicit 4-teacher Ascend recipe |
| `verl/trainer/distillation/fsdp/losses.py` | `reverse_kl_topk` implementation |
| `verl/workers/config/distillation.py` | `grad_diag_every`, `grad_diag_domain_key` |

## Related diagnostics

- [02 · Natural Reward Difference](../02_natural_reward_diff/README.md) — pre-training gap before any MOPD update.
- [01 · Token Visualization](../01_token_vis/README.md) — token-level KL peaks on a single rollout after MOPD steps.
- [04 · Overlap-Gated O²PD](../04_overlap_gated_loss/README.md) — alternative loss geometry focused on prefix + overlap rather than multi-domain gradients.
