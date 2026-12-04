#!/usr/bin/env bash
# Zero-shot greedy evaluation (temperature=0, max_tokens=2048) on MATH-500, AMC23, OlympiadBench.
# Accepts either a HuggingFace model directory or a verl FSDP checkpoint directory (global_step_N).
#
# Usage:
#   bash scripts/eval_greedy.sh models/Qwen2.5-1.5B-Instruct outputs/eval_base_1p5b 1
#   bash scripts/eval_greedy.sh outputs/1p5b-g16-s64/checkpoints/global_step_64 outputs/eval_g16_s64 1
#   bash scripts/eval_greedy.sh outputs/7b-g8-s128/checkpoints/global_step_128 outputs/eval_7b_g8_s128 2
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data}"

TARGET_PATH="${1:?Usage: eval_greedy.sh <model_or_ckpt_dir> <eval_output_dir> [tp_size]}"
EVAL_OUT="${2:?Usage: eval_greedy.sh <model_or_ckpt_dir> <eval_output_dir> [tp_size]}"
TP_SIZE="${3:-1}"

MODEL_PATH="$TARGET_PATH"
if [[ -d "$TARGET_PATH/actor" ]]; then
  MERGED_DIR="${TARGET_PATH}/hf_merged"
  if [[ ! -f "$MERGED_DIR/config.json" ]]; then
    echo "Merging FSDP actor shards -> $MERGED_DIR ..."
    python3 -m verl.model_merger merge \
      --backend fsdp \
      --local_dir "$TARGET_PATH/actor" \
      --target_dir "$MERGED_DIR"
  fi
  MODEL_PATH="$MERGED_DIR"
fi

python3 -u "$REPO_DIR/src/evaluate_math.py" generate \
  --data-dir "$DATA_DIR" \
  --model "$MODEL_PATH" \
  --output "$EVAL_OUT" \
  --max-tokens 2048 \
  --tensor-parallel-size "$TP_SIZE"

python3 -u "$REPO_DIR/src/evaluate_math.py" grade \
  --output "$EVAL_OUT"
