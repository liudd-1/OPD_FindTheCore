# 02 · Natural Reward Difference (No Training)

[Back to master index](../../README.md)

## Motivation

Before any distillation update, a student and a teacher already induce different trajectory distributions and different self-confidence on those trajectories. If that **natural gap** is tiny, distillation has little to teach. If it is huge and concentrated on a few prompts, later training metrics may be dominated by a subset of the data rather than by the loss design.

This tool measures that gap with **frozen weights**:

> Teacher and student generate independently on the same prompts.  
> Each model scores its own continuation by mean token log-probability.  
> We analyze \(\Delta = r_{\mathrm{teacher}} - r_{\mathrm{student}}\).

No optimizer step is taken. The result is a clean pre-training baseline for how far the two policies already are in a dense reward sense.

## What “natural reward” means here

Outcome-level task reward (exact-match / verifier score) is sparse and often zero for both models on hard math. For localization we instead use a **dense proxy**:

\[
r(y\mid x) = \frac{1}{|y|}\sum_{t=1}^{|y|}\log \pi(y_t\mid x, y_{<t})
\]

computed under the same model that generated \(y\). Intuitively:

- higher \(r\) means the model assigns higher average probability to the tokens it chose
- teacher − student \(\Delta\) is large when the teacher’s own rollouts are more self-consistent / higher-likelihood than the student’s

This is not a substitute for task accuracy. It is a **behavioral confidence / fluency gap** that often correlates with whether distillation has a strong learning signal before any parameter movement.

## What the tool does

1. Load DAPO-Math-17K prompts from parquet (`TRAIN_FILE`).
2. For each of `NUM_PROMPTS` prompts:
   - sample a student continuation
   - sample a teacher continuation
   - score each continuation under its own model with mean token logprob
3. Aggregate \(\Delta\) statistics: mean, std, median, p10/p90, fraction where teacher is higher.
4. Save per-prompt records and statistical plots.

## How to interpret the results

| Observation | Likely implication |
|-------------|--------------------|
| Mean \(\Delta \approx 0\), tight distribution | Little natural gap; distillation gains may be small or come from distributional (top-k) signal rather than sampled-token reward |
| Mean \(\Delta > 0\), moderate spread | Teacher rollouts are systematically higher-likelihood; PG-style reverse KL has a clear direction |
| Heavy right tail | A minority of prompts dominate the gap; inspect those prompts before trusting average metrics |
| Many negative \(\Delta\) | Student sometimes more self-consistent than teacher on its own samples; can indicate format / length / verbosity mismatch rather than “student already better” |

Also compare `student_len` vs `teacher_len` in `per_prompt.json`. Large length mismatches can move mean-logprob even when content quality is similar.

## When to use it

- As a **pre-flight check** before expensive 16-NPU training.
- To compare student/teacher pairs (1.7B↔8B vs other checkpoints) under identical prompts.
- To decide whether a run should emphasize task rewards, pure distillation, or both.

## Launch

```bash
bash diagnostics/02_natural_reward_diff/run_natural_reward_diff_ascend.sh
```

Example overrides:

```bash
NUM_PROMPTS=128 MAX_NEW_TOKENS=1024 \
  bash diagnostics/02_natural_reward_diff/run_natural_reward_diff_ascend.sh
```

## Hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Frozen student |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Frozen teacher |
| `TRAIN_FILE` | `$OPD_DATA_ROOT/dapo-math-17k/train.parquet` | Prompt source |
| `NUM_PROMPTS` | `64` | Number of prompts to evaluate |
| `MAX_NEW_TOKENS` | `512` | Generation cap for this probe |
| `ROLLOUT_TEMPERATURE` | `1.0` | Sampling temperature for both models |
| `REWARD_DIFF_DEVICE` | `npu:0` | Device |
| `OUTPUT_DIR` | `$OPD_OUTPUT_ROOT/natural_reward_diff` | Artifact directory |

## Outputs

| File | Contents |
|------|----------|
| `per_prompt.json` | Per-prompt student/teacher rewards, \(\Delta\), lengths, text previews |
| `summary.json` | `mean_delta`, `std_delta`, `median_delta`, `p10`, `p90`, `frac_teacher_higher` |
| `natural_reward_diff.png` | Histogram of \(\Delta\) and sorted \(\Delta\) curve |

## Implementation notes

- Entry point: `diagnostics/02_natural_reward_diff/natural_reward_diff.py`
- Prompts are extracted from the parquet `prompt` field (chat-style JSON or plain text).
- Chat template uses `enable_thinking=False`.
- Models remain in `eval()` mode for the entire run.
