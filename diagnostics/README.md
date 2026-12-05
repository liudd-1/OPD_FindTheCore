# Diagnostics

Each subdirectory is one problem-localization method for OPD / MOPD. Every method has:

- a dedicated English README that explains **motivation, method, interpretation, hyperparameters, and outputs**
- an Ascend launch script
- optional Python entrypoints / hooks

## Index

| Dir | Capability | README |
|-----|------------|--------|
| `01_token_vis/` | Top-KL token localization + entropy overlay | [README](01_token_vis/README.md) |
| `02_natural_reward_diff/` | Frozen teacher–student natural reward gap | [README](02_natural_reward_diff/README.md) |
| `03_prefix_truncation_js/` | Prefix truncation, loss renormalization, JS influence | [README](03_prefix_truncation_js/README.md) |
| `04_overlap_gated_loss/` | O²PD overlap-gated α-KL training | [README](04_overlap_gated_loss/README.md) |
| `05_mopd_grad_diag/` | MOPD KL+Policy + read-only gradient matrices | [README](05_mopd_grad_diag/README.md) |

Master repository index: [`../README.md`](../README.md).
