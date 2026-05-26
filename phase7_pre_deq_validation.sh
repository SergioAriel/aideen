#!/usr/bin/env bash
# Phase 7 pre-DEQ entity validation runner.
# WARNING: expensive run. Execute manually only.
# This script is intentionally not run by the agent.
set -euo pipefail

mkdir -p logs/contextual_memory_validation

run_case() {
  local name="$1"
  local k="$2"
  local seed="$3"
  local context="$4"

  echo ""
  echo "===== running ${name} ====="
  AIDEEN_BLOCK_DEQ_K="$k" \
  AIDEEN_BLOCK_DEQ_STEPS=2000 \
  AIDEEN_BLOCK_DEQ_TOKEN_SEED="$seed" \
  AIDEEN_BLOCK_DEQ_MEMORY=true \
  AIDEEN_BLOCK_DEQ_FPM=true \
  AIDEEN_BLOCK_DEQ_FPM_CONDITIONAL_GATE=true \
  AIDEEN_BLOCK_DEQ_FPM_TRAINABLE_GATE=true \
  AIDEEN_BLOCK_DEQ_FPM_GATE_REWARD_MODE=conditional \
  AIDEEN_BLOCK_DEQ_FPM_GATE_GAIN=100 \
  AIDEEN_BLOCK_DEQ_FPM_SIM_HIGH=0.75 \
  AIDEEN_BLOCK_DEQ_FPM_COND_TOTAL_STEPS=2000 \
  AIDEEN_BLOCK_DEQ_FPM_MIN_STABILITY=0.35 \
  AIDEEN_BLOCK_DEQ_FPM_TARGET=utility_aligned_delta \
  AIDEEN_BLOCK_DEQ_FPM_RETRIEVAL_QUALITY=linear \
  AIDEEN_BLOCK_DEQ_PRE_DEQ_INPUT_CONTEXT="$context" \
  AIDEEN_BLOCK_DEQ_TRAIN_PRE_DEQ_CONTEXT=true \
  AIDEEN_BLOCK_DEQ_PRE_DEQ_CONTEXT_LR=0.05 \
  AIDEEN_BLOCK_DEQ_TRAIN_DECODER=true \
  cargo run -p aideen-training --bin block_deq_probe \
  | tee "logs/contextual_memory_validation/${name}.log"
}

# K=16 checks whether learned relation still helps when token grouping is less extreme.
run_case "k16_raw_seed0" 16 0 raw
run_case "k16_learned_relation_seed0" 16 0 residual_learned_relation_entity

# K=32 seed shift checks whether the K=32 gain survives a different synthetic token phase.
run_case "k32_raw_seed13" 32 13 raw
run_case "k32_learned_relation_seed13" 32 13 residual_learned_relation_entity
