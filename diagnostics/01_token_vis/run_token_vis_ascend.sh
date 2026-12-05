#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/configs/opd_findthecore/common.env"

TOP_KL="${TOP_KL:-10}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
DEVICE="${TOKEN_VIS_DEVICE:-npu:0}"
OUTPUT_DIR="${OUTPUT_DIR:-${OPD_OUTPUT_ROOT}/token_vis}"
PROMPT_FILE="${PROMPT_FILE:-}"

ARGS=(
  --student-model "${STUDENT_MODEL}"
  --teacher-model "${TEACHER_MODEL}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --temperature "${ROLLOUT_TEMPERATURE}"
  --top-kl "${TOP_KL}"
  --device "${DEVICE}"
  --output-dir "${OUTPUT_DIR}"
)
if [[ -n "${PROMPT_FILE}" ]]; then
  ARGS+=(--prompt-file "${PROMPT_FILE}")
fi

python3 "${SCRIPT_DIR}/token_vis.py" "${ARGS[@]}" "$@"
