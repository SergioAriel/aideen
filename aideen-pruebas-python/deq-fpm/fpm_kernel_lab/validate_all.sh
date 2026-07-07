#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-$ROOT/../.venv/bin/python}"
REPEAT=1
KEEP=0
FULL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PY="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --keep-fixtures) KEEP=1; shift ;;
    --full) FULL=1; shift ;;
    --quick) FULL=0; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

FIX="$ROOT/fixtures/validate_all"
RUNNER="$ROOT/rust_runner"

cleanup() {
  if [[ "$KEEP" -eq 0 ]]; then
    rm -rf "$FIX"
  fi
}
trap cleanup EXIT

run() {
  printf "\n$*\n"
  "$@"
}

section() {
  printf "\n============================================================\n"
  echo "$1"
  echo "============================================================"
}

rm -rf "$FIX"
mkdir -p "$FIX"

section "Syntax and Rust compile checks"
run "$PY" -m py_compile \
  "$ROOT/export_fixture.py" \
  "$ROOT/export_proposal_fixture.py" \
  "$ROOT/export_context_fixture.py" \
  "$ROOT/export_core_iteration_fixture.py" \
  "$ROOT/export_deq_solve_fixture.py" \
  "$ROOT/export_logits_fixture.py" \
  "$ROOT/export_loss_fixture.py" \
  "$ROOT/export_logits_backward_fixture.py" \
  "$ROOT/export_full_solve_fixture.py" \
  "$ROOT/export_core_backward_fixture.py" \
  "$ROOT/export_core_unext_backward_fixture.py"
run cargo check --quiet --manifest-path "$RUNNER/Cargo.toml" --bins

section "erf/GELU numerical candidate audit"
run "$PY" -u "$ROOT/validate_erf_gelu.py"

section "Memory scan forward"
MEM_FIX="$FIX/memory_scan"
run "$PY" -u "$ROOT/export_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --boundary-mode random --out-dir "$MEM_FIX"
run "$PY" -u "$ROOT/validate_fixture.py" "$MEM_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin fpm_kernel_runner -- "$MEM_FIX" both --repeat "$REPEAT"

section "Proposal forward"
PROP_FIX="$FIX/proposal"
run "$PY" -u "$ROOT/export_proposal_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --out-dir "$PROP_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin proposal -- "$PROP_FIX" --repeat "$REPEAT"

section "Context forward"
CTX_FIX="$FIX/context"
run "$PY" -u "$ROOT/export_context_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --out-dir "$CTX_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin context -- "$CTX_FIX" --repeat "$REPEAT"

section "Core iteration forward"
CORE_FIX="$FIX/core_iteration"
run "$PY" -u "$ROOT/export_core_iteration_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --boundary-mode random --out-dir "$CORE_FIX"
run "$PY" -u "$ROOT/validate_core_iteration_fixture.py" "$CORE_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin core_iteration -- "$CORE_FIX" --repeat "$REPEAT"

section "DEQ solve forward"
SOLVE_FIX="$FIX/deq_solve"
run "$PY" -u "$ROOT/export_deq_solve_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --boundary-mode random --context-mode precompute --out-dir "$SOLVE_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin core_solve -- "$SOLVE_FIX" --repeat "$REPEAT"

section "Logits and loss forward"
LOGITS_FIX="$FIX/logits"
run "$PY" -u "$ROOT/export_logits_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --out-dir "$LOGITS_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin logits -- "$LOGITS_FIX" --repeat "$REPEAT"
LOSS_FIX="$FIX/loss"
run "$PY" -u "$ROOT/export_loss_fixture.py" --batch-size 2 --seq-len 16 --vocab-size 256 --seed 0 --out-dir "$LOSS_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin loss -- "$LOSS_FIX" --repeat "$REPEAT"

section "Backward: loss, logits, core u_next"
LB_FIX="$FIX/logits_backward"
run "$PY" -u "$ROOT/export_logits_backward_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --out-dir "$LB_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin logits_backward -- "$LB_FIX" --repeat "$REPEAT"
UNEXT_FIX="$FIX/core_unext_backward"
run "$PY" -u "$ROOT/export_core_unext_backward_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --out-dir "$UNEXT_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin core_unext_backward -- "$UNEXT_FIX" --repeat "$REPEAT"

section "Integrated full solve modes"
FULL_FIX="$FIX/full_solve_phantom1"
run "$PY" -u "$ROOT/export_full_solve_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --boundary-mode random --phantom-steps 1 --out-dir "$FULL_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin full_solve -- "$FULL_FIX" --repeat "$REPEAT" --backward-mode eval
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin full_solve -- "$FULL_FIX" --repeat "$REPEAT" --backward-mode phantom_1
FULLK_FIX="$FIX/full_solve_phantom2"
run "$PY" -u "$ROOT/export_full_solve_fixture.py" --device cpu --batch-size 2 --seq-len 16 --d-model 32 --seed 0 --boundary-mode random --phantom-steps 2 --out-dir "$FULLK_FIX"
run cargo run --quiet --manifest-path "$RUNNER/Cargo.toml" --bin full_solve -- "$FULLK_FIX" --repeat "$REPEAT" --backward-mode phantom_k --phantom-steps 2

if [[ "$FULL" -eq 1 ]]; then
  section "Full forward matrix"
  run "$PY" -u "$ROOT/run_full_forward_matrix.py" --python "$PY" --repeat "$REPEAT"
fi

section "validate_all complete"
echo "PASS"
