#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/configs/opd_findthecore/common.env"

PREFIX_RATIO="${PREFIX_RATIO:-0.50}"
TOPK="${DISTILLATION_TOPK:-64}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
DEVICE="${PREFIX_JS_DEVICE:-npu:0}"
OUTPUT_DIR="${OUTPUT_DIR:-${OPD_OUTPUT_ROOT}/prefix_truncation_js}"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

python3 "${SCRIPT_DIR}/prefix_truncation_js.py" \
  --student-model "${STUDENT_MODEL}" \
  --teacher-model "${TEACHER_MODEL}" \
  --prefix-ratio "${PREFIX_RATIO}" \
  --topk "${TOPK}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --temperature "${ROLLOUT_TEMPERATURE}" \
  --device "${DEVICE}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
