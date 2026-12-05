# OPD_FindTheCore

This project is published as **OPD_FindTheCore**. Upstream verl documentation is preserved in `README.verl.md`.


On-Policy Distillation (OPD) / Multi-teacher OPD (MOPD) **problem-localization** toolkit built on [verl](README.verl.md).

Default recipe:

| Knob | Value |
|------|-------|
| Student | `Qwen/Qwen3-1.7B` |
| Teacher | `Qwen/Qwen3-8B` |
| Loss | `reverse_kl_topk` (top-64 reverse KL, intersection-renormalized) |
| Devices | 16 Ascend NPUs (8 student FSDP + 8 teacher pool) |
| Data | DAPO-Math-17K |
| Max response | 4096 |
| Prompt length | 1536 |
| Batch | train 64 / mini 16 / micro 4 |
| LR | `2e-6` AdamW |

## Diagnostic index

| # | Method | Launch script | README |
|---|--------|---------------|--------|
| 01 | Token KL visualization + entropy | [`diagnostics/01_token_vis/run_token_vis_ascend.sh`](diagnostics/01_token_vis/run_token_vis_ascend.sh) | [`diagnostics/01_token_vis/README.md`](diagnostics/01_token_vis/README.md) |
| 02 | Natural reward gap (no training) | [`diagnostics/02_natural_reward_diff/run_natural_reward_diff_ascend.sh`](diagnostics/02_natural_reward_diff/run_natural_reward_diff_ascend.sh) | [`diagnostics/02_natural_reward_diff/README.md`](diagnostics/02_natural_reward_diff/README.md) |
| 03 | Prefix truncation + JS influence | [`diagnostics/03_prefix_truncation_js/run_prefix_truncation_js_ascend.sh`](diagnostics/03_prefix_truncation_js/run_prefix_truncation_js_ascend.sh) | [`diagnostics/03_prefix_truncation_js/README.md`](diagnostics/03_prefix_truncation_js/README.md) |
| 04 | Overlap-gated O²PD loss | [`diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh`](diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh) | [`diagnostics/04_overlap_gated_loss/README.md`](diagnostics/04_overlap_gated_loss/README.md) |
| 05 | MOPD (KL+Policy) + grad diagnosis | [`diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh`](diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh) | [`diagnostics/05_mopd_grad_diag/README.md`](diagnostics/05_mopd_grad_diag/README.md) |

Shared defaults live in [`configs/opd_findthecore/common.env`](configs/opd_findthecore/common.env). Baseline OPD training launcher: [`examples/opd_findthecore/run_opd_ascend.sh`](examples/opd_findthecore/run_opd_ascend.sh).

## Quick start

```bash
# 1) Data
bash scripts/prepare_dapo17k.sh

# 2) Baseline OPD (top-64 reverse KL, 16 NPUs)
bash examples/opd_findthecore/run_opd_ascend.sh

# 3) Any diagnostic
bash diagnostics/01_token_vis/run_token_vis_ascend.sh
bash diagnostics/04_overlap_gated_loss/run_o2pd_ascend.sh
GRAD_DIAG_EVERY=50 bash diagnostics/05_mopd_grad_diag/run_mopd_grad_diag_ascend.sh
```

Environment variables override every script hyperparameter (`STUDENT_MODEL`, `TEACHER_MODEL`, `PREFIX_RATIO`, `DISTILLATION_TOPK`, …).

## Layout

```
OPD_FindTheCore/
├── README.md                          # this file
├── README.verl.md                     # upstream verl README
├── configs/opd_findthecore/common.env
├── diagnostics/0{1-5}_*/              # one method per directory
├── examples/opd_findthecore/          # Ascend training entrypoints
├── scripts/prepare_dapo17k.sh
└── verl/                              # framework + OPD extensions
    └── trainer/distillation/
        ├── opd_extensions.py
        ├── fsdp/losses.py             # reverse_kl_topk, alpha_kl_topk
        └── diagnostics/grad_diag.py
```

## Loss modes added

| `loss_mode` | Role |
|-------------|------|
| `reverse_kl_topk` | Intersection-renormalized reverse KL (default, topk=64) |
| `alpha_kl_topk` | O²PD overlap-gated α-divergence + optional support switch |

Prefix truncation for any mode: `distillation.distillation_loss.prefix_ratio=<0–1]`.

## Tests

```bash
pytest tests/opd_findthecore -q
```
