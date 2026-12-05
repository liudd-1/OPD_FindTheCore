#!/usr/bin/env bash
# O²PD: overlap-gated α-KL on a reliable prefix (default prefix_ratio=0.2).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/configs/opd_findthecore/common.env"

export DISTILLATION_LOSS_MODE="${DISTILLATION_LOSS_MODE:-alpha_kl_topk}"
export DISTILLATION_TOPK="${DISTILLATION_TOPK:-16}"
export PREFIX_RATIO="${PREFIX_RATIO:-0.2}"
export OVERLAP_SWITCH="${OVERLAP_SWITCH:-True}"
export USE_POLICY_GRADIENT="${USE_POLICY_GRADIENT:-False}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-o2pd_qwen3_1p7b_from_8b_alpha_kl}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-200}"

bash "${REPO_ROOT}/examples/opd_findthecore/run_opd_ascend.sh" "$@"
