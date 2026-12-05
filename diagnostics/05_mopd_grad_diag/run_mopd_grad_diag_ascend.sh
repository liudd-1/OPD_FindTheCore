#!/usr/bin/env bash
# MOPD (KL + Policy) with read-only 4-domain × 2-head gradient diagnosis.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/configs/opd_findthecore/common.env"

export DISTILLATION_LOSS_MODE="${DISTILLATION_LOSS_MODE:-reverse_kl_topk}"
export DISTILLATION_TOPK="${DISTILLATION_TOPK:-64}"
export USE_POLICY_GRADIENT="${USE_POLICY_GRADIENT:-True}"
export GRAD_DIAG_EVERY="${GRAD_DIAG_EVERY:-50}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-mopd_qwen3_1p7b_kl_policy_grad_diag}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-200}"
export PREFIX_RATIO="${PREFIX_RATIO:-1.0}"
export OVERLAP_SWITCH="${OVERLAP_SWITCH:-True}"

MATH_TRAIN="${MATH_TRAIN:-${TRAIN_FILE}}"
CODE_TRAIN="${CODE_TRAIN:-${OPD_DATA_ROOT}/mopd-domains/code/train.parquet}"
IF_TRAIN="${IF_TRAIN:-${OPD_DATA_ROOT}/mopd-domains/if/train.parquet}"
SCIENCE_TRAIN="${SCIENCE_TRAIN:-${OPD_DATA_ROOT}/mopd-domains/science/train.parquet}"

if [[ -f "${CODE_TRAIN}" && -f "${IF_TRAIN}" && -f "${SCIENCE_TRAIN}" ]]; then
  echo "[mopd] multi-domain mix detected"
  export TRAIN_FILE_OVERRIDE="['${MATH_TRAIN}','${CODE_TRAIN}','${IF_TRAIN}','${SCIENCE_TRAIN}']"
  bash "${SCRIPT_DIR}/run_mopd_multiteacher_ascend.sh" "$@"
else
  echo "[mopd] domain mix not found; running single-teacher KL+Policy with grad_diag enabled"
  bash "${REPO_ROOT}/examples/opd_findthecore/run_opd_ascend.sh" "$@"
fi
