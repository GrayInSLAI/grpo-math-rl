#!/usr/bin/env bash
# 4-GPU (4x H100 80GB, FSDP + vLLM TP=2) GRPO training for Qwen2.5-7B-Instruct.
#
# Usage:
#   bash scripts/train_7b.sh 8     # G = 8, 128 steps (checkpoints saved at steps 64 and 128)
#   bash scripts/train_7b.sh 16    # G = 16, 128 steps (checkpoints saved at steps 64 and 128)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data}"
MODEL_DIR="${MODEL_DIR:-$REPO_DIR/models}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/outputs}"

G="${1:?Usage: train_7b.sh <8|16>}"
EXP_NAME="7b-g${G}-s128"
RUN_DIR="$OUTPUT_DIR/$EXP_NAME"
mkdir -p "$RUN_DIR"

export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

python3 -u -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.norm_adv_by_std_in_grpo=True \
  algorithm.use_kl_in_reward=False \
  data.train_files="$DATA_DIR/processed/math/train.parquet" \
  data.val_files="$DATA_DIR/processed/math/val_stub.parquet" \
  data.train_batch_size=16 \
  data.shuffle=False \
  data.seed=42 \
  data.dataloader_num_workers=0 \
  data.max_prompt_length=2048 \
  data.max_response_length=2048 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  actor_rollout_ref.model.path="$MODEL_DIR/Qwen2.5-7B-Instruct" \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
  actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.checkpoint.save_contents="[model,optimizer,extra]" \
  actor_rollout_ref.actor.checkpoint.load_contents="[model,optimizer,extra]" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.max_num_seqs=256 \
  actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
  actor_rollout_ref.rollout.max_model_len=4096 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.n="$G" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.logger="[console]" \
  trainer.project_name=grpo-math-study \
  trainer.experiment_name="$EXP_NAME" \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.val_before_train=False \
  trainer.test_freq=-1 \
  trainer.save_freq=64 \
  trainer.max_actor_ckpt_to_keep=2 \
  trainer.total_training_steps=128 \
  trainer.total_epochs=1 \
  trainer.default_local_dir="$RUN_DIR/checkpoints" \
  trainer.rollout_data_dir="$RUN_DIR/rollouts" \
  2>&1 | tee -a "$RUN_DIR/train.log"
