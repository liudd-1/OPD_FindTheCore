# 02 · Natural Reward Difference (no training)

Freeze both models. On DAPO-17K prompts, sample independent rollouts from the student and the teacher, score each continuation by its own mean token log-probability (dense natural reward proxy), and compare teacher − student.

## Launch

```bash
bash diagnostics/02_natural_reward_diff/run_natural_reward_diff_ascend.sh
```

### Key hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Frozen student |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Frozen teacher |
| `TRAIN_FILE` | `$OPD_DATA_ROOT/dapo-math-17k/train.parquet` | Prompt source |
| `NUM_PROMPTS` | `64` | Number of prompts |
| `MAX_NEW_TOKENS` | `512` | Generation cap for this probe |
| `REWARD_DIFF_DEVICE` | `npu:0` | Device |
| `OUTPUT_DIR` | `$OPD_OUTPUT_ROOT/natural_reward_diff` | Artifacts |

## Outputs

- `per_prompt.json` — per-prompt rewards and previews
- `summary.json` — mean / std / percentiles of Δ
- `natural_reward_diff.png` — histogram + sorted curve
