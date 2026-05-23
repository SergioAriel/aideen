#!/usr/bin/env bash
set -euo pipefail
BIN=./target/release/block_deq_probe

COMMON="AIDEEN_BLOCK_DEQ_STEPS=200 \
  AIDEEN_BLOCK_DEQ_MEMORY=true \
  AIDEEN_BLOCK_DEQ_FPM=true \
  AIDEEN_BLOCK_DEQ_FPM_CONDITIONAL_GATE=true \
  AIDEEN_BLOCK_DEQ_FPM_SIM_HIGH=0.75 \
  AIDEEN_BLOCK_DEQ_FPM_COND_TOTAL_STEPS=200 \
  AIDEEN_BLOCK_DEQ_FPM_MIN_STABILITY=0.35 \
  AIDEEN_BLOCK_DEQ_VALUE_MODE=SmoothedDeltaH"

run_cfg() {
  local label="$1"
  shift
  echo ""
  echo "====== $label ======"
  eval "env $COMMON $* $BIN" 2>/dev/null \
    | grep -E "^(summary|--- |  )" \
    | grep -v "^  block_"
}

run_cfg "1_heuristic_only"
run_cfg "2_trainable_lr0.005" "AIDEEN_BLOCK_DEQ_FPM_TRAINABLE_GATE=true AIDEEN_BLOCK_DEQ_FPM_GATE_LR=0.005"
run_cfg "3_trainable_lr0.01"  "AIDEEN_BLOCK_DEQ_FPM_TRAINABLE_GATE=true AIDEEN_BLOCK_DEQ_FPM_GATE_LR=0.01"
run_cfg "4_trainable_lr0.05"  "AIDEEN_BLOCK_DEQ_FPM_TRAINABLE_GATE=true AIDEEN_BLOCK_DEQ_FPM_GATE_LR=0.05"
run_cfg "5_trainable_lr0.1"   "AIDEEN_BLOCK_DEQ_FPM_TRAINABLE_GATE=true AIDEEN_BLOCK_DEQ_FPM_GATE_LR=0.1"
