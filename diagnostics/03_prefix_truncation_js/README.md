# 03 · Prefix Truncation + JS Divergence

[Back to master index](../../README.md)

## Motivation

Full-response distillation treats every token equally. In practice, later tokens are often:

- more repetitive
- more format-sensitive
- less reliable as teacher targets once the student has already drifted

O²PD-style recipes therefore optimize only a **reliable prefix**. Before adopting that as a training default, this diagnostic asks three concrete questions on one student rollout:

1. If we keep only the first `PREFIX_RATIO` of tokens for the loss, what happens to the loss magnitude after renormalization?
2. Does the prefix change teacher/student predictive disagreement more than the suffix? (JS divergence)
3. Is that prefix influence **positive or negative** for teacher likelihood of the student’s tokens? (target log-probability)

## Core definitions

### Prefix truncation and loss renormalization

Let a response have length \(L\) and choose ratio \(\rho\in(0,1]\) (`PREFIX_RATIO`).

- Keep the first \(\lceil \rho L\rceil\) tokens in the loss mask.
- Zero the remainder (they are still generated; they simply do not enter the loss).
- If the mean loss over kept tokens is \(\mathcal{L}_{\mathrm{kept}}\), report the renormalized value

\[
\mathcal{L}_{\mathrm{norm}} = \frac{\mathcal{L}_{\mathrm{kept}}}{\rho}.
\]

Example: \(\rho=0.50\) means “supervise the first half, then divide that loss by 0.5” so the kept span retains unit weight in the objective.

The same switch is available in training:

```text
distillation.distillation_loss.prefix_ratio=0.50
```

### Reverse KL on the kept span

For localization we compute a top-k renormalized reverse KL at each position (default `topk=64`), then average it under the prefix mask.

### Jensen–Shannon divergence (prefix impact)

At each position we compare teacher and student top-k predictive distributions with JS divergence:

\[
\mathrm{JS}(P,Q)=\tfrac12\mathrm{KL}(P\|M)+\tfrac12\mathrm{KL}(Q\|M),\quad M=\tfrac12(P+Q).
\]

We aggregate JS on the prefix vs the suffix. A large prefix/suffix JS gap means the early context changes (or concentrates) teacher–student disagreement differently from the late context.

### Target log-probability sign

Let \(\log\nu(y_t\mid s_t)\) be the teacher log-probability of the student-sampled token. Compare mean target logP on prefix vs suffix:

\[
\mathrm{influence}=\mathbb{E}_{\mathrm{prefix}}[\log\nu(y_t)]-\mathbb{E}_{\mathrm{suffix}}[\log\nu(y_t)].
\]

- **positive**: teacher assigns higher probability to student tokens on the prefix than on the suffix → prefix supervision is directionally helpful for matching the teacher on the student’s own trajectory.
- **negative**: the opposite; early tokens may be a worse distillation target than later ones for this rollout.

## What the tool does

1. Sample a student rollout for one prompt.
2. Score student and teacher logits on that sequence.
3. Build a prefix mask at `PREFIX_RATIO`.
4. Compute kept reverse-KL loss, renormalized loss, prefix/suffix JS, and influence sign.
5. Plot per-token reverse KL and JS with the cut marked.

## How to interpret the results

| Signal | Interpretation |
|--------|----------------|
| `loss_normalized` close to full-response loss | Late tokens added little extra distillation signal |
| `loss_normalized` much larger than raw kept mean | Short prefixes carry concentrated disagreement; renormalization amplifies them |
| `js_prefix > js_suffix` | Teacher/student distributions diverge more in the early span |
| `prefix_influence_sign=positive` | Prefer optimizing the prefix for this trajectory |
| `prefix_influence_sign=negative` | Prefix-only training may discard the more teacher-aligned part of the sequence |

Sweep \(\rho \in \{0.2, 0.5, 0.8, 1.0\}\) on the same prompt / seed family when choosing a training default.

## When to use it

- Before enabling O²PD-style `prefix_ratio=0.2` training.
- When comparing “optimize early reasoning” vs “optimize full chain”.
- When JS / target-logP diagnostics are needed to justify a prefix policy beyond loss curves alone.

## Launch

```bash
PREFIX_RATIO=0.50 bash diagnostics/03_prefix_truncation_js/run_prefix_truncation_js_ascend.sh
```

Sweep example:

```bash
for r in 0.20 0.50 0.80 1.00; do
  OUTPUT_DIR=$OPD_OUTPUT_ROOT/prefix_js_r${r} PREFIX_RATIO=$r \
    bash diagnostics/03_prefix_truncation_js/run_prefix_truncation_js_ascend.sh
done
```

## Hyperparameters

| Variable | Default | Meaning |
|----------|---------|---------|
| `PREFIX_RATIO` | `0.50` | Leading fraction kept in the loss; also used as the renormalization divisor |
| `DISTILLATION_TOPK` | `64` | Top-k width for reverse KL / JS |
| `STUDENT_MODEL` | `Qwen/Qwen3-1.7B` | Student |
| `TEACHER_MODEL` | `Qwen/Qwen3-8B` | Teacher |
| `MAX_NEW_TOKENS` | `512` | Rollout length for this probe |
| `PREFIX_JS_DEVICE` | `npu:0` | Device |
| `OUTPUT_DIR` | `$OPD_OUTPUT_ROOT/prefix_truncation_js` | Artifact directory |

## Outputs

| File | Contents |
|------|----------|
| `summary.json` | `prefix_ratio`, kept token count, raw/normalized loss, `js_prefix`, `js_suffix`, target logP means, `prefix_influence`, `prefix_influence_sign` |
| `prefix_truncation_js.png` | Per-token reverse KL and JS with the prefix cut marked |

## Implementation notes

- Probe entry: `diagnostics/03_prefix_truncation_js/prefix_truncation_js.py`
- Shared math: `verl/trainer/distillation/opd_extensions.py`
  - `apply_prefix_ratio_mask`
  - `normalize_loss_by_prefix_ratio`
  - `js_divergence_from_log_probs`
  - `reverse_kl_on_support`
- Training integration applies the same mask/normalization inside `verl/trainer/distillation/losses.py` whenever `distillation_loss.prefix_ratio < 1.0`.
