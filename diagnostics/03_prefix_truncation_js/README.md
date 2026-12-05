# 03 · Prefix Truncation + JS Divergence

Truncate the student rollout at `PREFIX_RATIO` (for example `0.50` keeps the first 50% of tokens). Tokens beyond the cut are loss-masked. The kept loss is divided by the same ratio so the prefix span keeps unit weight.

JS divergence compares teacher vs student top-k predictive distributions on the prefix vs suffix; target log-probability of student tokens decides whether the prefix influence is **positive** or **negative**.

## Launch

```bash
PREFIX_RATIO=0.50 bash diagnostics/03_prefix_truncation_js/run_prefix_truncation_js_ascend.sh
```

### Key hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `PREFIX_RATIO` | `0.50` | Keep leading fraction; mask the rest; divide loss by this ratio |
| `DISTILLATION_TOPK` | `64` | Top-k width for reverse KL / JS |
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Student |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Teacher |
| `OUTPUT_DIR` | `$OPD_OUTPUT_ROOT/prefix_truncation_js` | Artifacts |

Training-time equivalent switch:

```text
distillation.distillation_loss.prefix_ratio=0.50
```

## Outputs

- `summary.json` — normalized loss, JS prefix/suffix, influence sign
- `prefix_truncation_js.png` — per-token reverse KL and JS with the cut marked
