# 01 · Token Visualization (`token_vis`)

Print and plot the **top-10 KL tokens** from a natural student rollout scored by the teacher, with per-token student entropy overlaid.

## What it shows

- Relative position of each response token
- Per-token reverse-KL contribution `log π_student(y_t) − log ν_teacher(y_t)`
- Decoded token string
- Student next-token entropy at the same positions

## Launch

```bash
bash diagnostics/01_token_vis/run_token_vis_ascend.sh
```

### Key hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Student checkpoint / HF id |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Teacher checkpoint / HF id |
| `TOP_KL` | `10` | How many largest-|KL| tokens to annotate |
| `MAX_NEW_TOKENS` | `512` | Rollout length for this probe |
| `TOKEN_VIS_DEVICE` | `npu:0` | Device for both models |
| `OUTPUT_DIR` | `$OPD_OUTPUT_ROOT/token_vis` | JSON + PNG destination |
| `PROMPT_FILE` | empty | Optional path to a prompt text file |

## Outputs

- `top_kl_tokens.json` — ranked table of position / token / KL / entropy
- `token_vis.png` — dual-axis sequence plot
