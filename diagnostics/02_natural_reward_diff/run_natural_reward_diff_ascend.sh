#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/configs/opd_findthecore/common.env"

NUM_PROMPTS="${NUM_PROMPTS:-64}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
DEVICE="${REWARD_DIFF_DEVICE:-npu:0}"
OUTPUT_DIR="${OUTPUT_DIR:-${OPD_OUTPUT_ROOT}/natural_reward_diff}"

python3 "${SCRIPT_DIR}/natural_reward_diff.py" \
  --student-model "${STUDENT_MODEL}" \
  --teacher-model "${TEACHER_MODEL}" \
  --train-file "${TRAIN_FILE}" \
  --num-prompts "${NUM_PROMPTS}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --temperature "${ROLLOUT_TEMPERATURE}" \
  --device "${DEVICE}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
