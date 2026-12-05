#!/usr/bin/env bash
# Baseline OPD on 16 Ascend NPUs: Qwen3-1.7B student + Qwen3-8B teacher,
# DAPO-Math-17K, response 4096, default reverse_kl_topk@64.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/configs/opd_findthecore/common.env"

cd "${REPO_ROOT}"

project_name="${PROJECT_NAME:-OPD_FindTheCore}"
experiment_name="${EXPERIMENT_NAME:-opd_qwen3_1p7b_from_8b_reverse_kl_topk64}"
ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU:-12288}"
save_freq="${SAVE_FREQ:-50}"
test_freq="${TEST_FREQ:--1}"
max_num_tokens=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1 ))

PREFIX_RATIO="${PREFIX_RATIO:-1.0}"
OVERLAP_SWITCH="${OVERLAP_SWITCH:-True}"
GRAD_DIAG_EVERY="${GRAD_DIAG_EVERY:-0}"

DATA=(
  algorithm.adv_estimator=grpo
  algorithm.use_kl_in_reward=False
  data.train_files="${TRAIN_FILE}"
  data.val_files="${VAL_FILE}"
  data.train_batch_size="${TRAIN_BATCH_SIZE}"
  data.max_prompt_length="${MAX_PROMPT_LENGTH}"
  data.max_response_length="${MAX_RESPONSE_LENGTH}"
  data.filter_overlong_prompts=True
  data.truncation=right
  data.shuffle=True
  data.seed=42
)

MODEL=(
  actor_rollout_ref.model.path="${STUDENT_MODEL}"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
  actor_rollout_ref.actor.strategy=fsdp2
  actor_rollout_ref.actor.optim.lr="${ACTOR_LR}"
  actor_rollout_ref.actor.optim.lr_warmup_steps=10
  actor_rollout_ref.actor.optim.weight_decay=0.01
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}"
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU}"
  actor_rollout_ref.actor.use_dynamic_bsz=False
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${ppo_max_token_len_per_gpu}"
  actor_rollout_ref.actor.fsdp_config.param_offload=True
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
  actor_rollout_ref.actor.use_kl_loss=False
  actor_rollout_ref.actor.entropy_coeff=0.0
  actor_rollout_ref.actor.grad_clip=1.0
)

ROLLOUT=(
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}"
  actor_rollout_ref.rollout.n="${ROLLOUT_N}"
  actor_rollout_ref.rollout.temperature="${ROLLOUT_TEMPERATURE}"
  actor_rollout_ref.rollout.max_model_len="${max_num_tokens}"
  actor_rollout_ref.rollout.prompt_length="${MAX_PROMPT_LENGTH}"
  actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LENGTH}"
  actor_rollout_ref.rollout.dtype=bfloat16
)

TRAINER=(
  trainer.balance_batch=True
  trainer.logger='["console"]'
  trainer.project_name="${project_name}"
  trainer.experiment_name="${experiment_name}"
  trainer.n_gpus_per_node="${NGPUS_PER_NODE}"
  trainer.nnodes="${NNODES}"
  trainer.val_before_train=False
  trainer.save_freq="${save_freq}"
  trainer.test_freq="${test_freq}"
  trainer.total_training_steps="${TOTAL_TRAINING_STEPS}"
  trainer.default_local_dir="${OPD_OUTPUT_ROOT}/${experiment_name}"
)

EXTRA=(
  distillation.enabled=True
  distillation.n_gpus_per_node="${TEACHER_WORLD_SIZE}"
  distillation.nnodes="${TEACHER_NNODES}"
  distillation.teacher_models.teacher_model.model_path="${TEACHER_MODEL}"
  distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size="${TEACHER_TP}"
  distillation.teacher_models.teacher_model.inference.name=vllm
  distillation.teacher_models.teacher_model.inference.gpu_memory_utilization="${TEACHER_GPU_MEM_UTIL}"
  distillation.teacher_models.teacher_model.inference.max_model_len="${max_num_tokens}"
  distillation.teacher_models.teacher_model.inference.dtype=bfloat16
  distillation.distillation_loss.loss_mode="${DISTILLATION_LOSS_MODE}"
  distillation.distillation_loss.topk="${DISTILLATION_TOPK}"
  distillation.distillation_loss.use_task_rewards=False
  distillation.distillation_loss.use_policy_gradient="${USE_POLICY_GRADIENT}"
  distillation.distillation_loss.loss_max_clamp=10.0
  distillation.distillation_loss.log_prob_min_clamp=-10.0
  distillation.distillation_loss.prefix_ratio="${PREFIX_RATIO}"
  distillation.distillation_loss.overlap_switch="${OVERLAP_SWITCH}"
  distillation.distillation_loss.grad_diag_every="${GRAD_DIAG_EVERY}"
)

python3 -m verl.trainer.main_ppo \
  "${DATA[@]}" \
  "${MODEL[@]}" \
  "${ACTOR[@]}" \
  "${ROLLOUT[@]}" \
  "${TRAINER[@]}" \
  "${EXTRA[@]}" \
  "$@"
