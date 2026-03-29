# Attention Sandbox

Date: 2026-03-28

## Purpose

`attn_sandbox` is an isolated CPU-only toy lab for comparing attention and explicit-memory variants without the maturity bias of the main GPU runtime.

It lives in:

- [/Users/sergiosolis/Programacion/AIDEEN/aideen-bench/src/bin/attn_sandbox/main.rs](/Users/sergiosolis/Programacion/AIDEEN/aideen-bench/src/bin/attn_sandbox/main.rs)

Run it with:

```bash
cargo run -p aideen-bench --bin attn_sandbox
```

Shorter exploratory run:

```bash
AIDEEN_SANDBOX_TOKENS=128 cargo run -p aideen-bench --bin attn_sandbox
```

Filter one case:

```bash
AIDEEN_SANDBOX_TOKENS=128 AIDEEN_SANDBOX_CASE_FILTER=iter-dense cargo run -p aideen-bench --bin attn_sandbox
```

## Root-Cause Framing

### Target failure mode

The main model comparisons were mixing:

- a mature baseline implementation
- against newer exploratory implementations
- inside a complex runtime with many unrelated costs

That made architecture conclusions too noisy.

### Structural rationale

This sandbox isolates:

- internal operator choice: `slot` vs `iter-dense`
- explicit memory choice: `none`, `slot-aware kv-quant`
- recall behavior of the memory mechanism itself

on the same toy DEQ loop, same weights, same synthetic token stream, same LM head.

### Anti-patch check

This is not a cosmetic benchmark. It changes the comparison locus:

- from "full production-ish runtime"
- to "minimal architecture-only environment"

so the measurements reflect the method more directly.

### Validation plan

The sandbox is considered usable if:

- it compiles and runs CPU-only
- it reports loss, iterations, convergence, elapsed time, TPS, and memory bytes/token
- all compared cases use the same config and token stream

## What it measures

- mean loss on a synthetic next-token task
- mean DEQ iterations
- mean max delta
- contractivity estimate
- convergence ratio
- elapsed time
- tokens per second
- estimated explicit-memory bytes per token
- memory self-recall:
  - `recall_top1`
  - `recall_cos`

## Current Cases

- `slot`
- `slot-kv-float`
- `slot-kv-quant`
- `iter-dense`
- `iter-dense-kv-float`
- `iter-dense-kv-quant`

Important:

- `*-kv-quant` now uses slot-aware KV generation plus base + residual int8 quantization
- this is closer to the TurboQuant idea than the first toy version
- it is still **not** a final faithful TurboQuant implementation

## First Sandbox Results

Using:

```bash
AIDEEN_SANDBOX_TOKENS=128 cargo run -p aideen-bench --bin attn_sandbox
```

Results:

- `slot`
  - `loss=4.5602`
  - `iters=10.22`
  - `contr=0.397`
  - `conv_ok=100%`
  - `elapsed=8.222s`
  - `tps=11.55`
  - `mem/token=0B`

- `slot-kv-quant`
  - `loss=4.5619`
  - `iters=8.09`
  - `contr=0.328`
  - `conv_ok=100%`
  - `elapsed=7.285s`
  - `tps=13.04`
  - `mem/token=400B`
  - `recall_top1=0.61`
  - `recall_cos=0.898`

- `iter-dense`
  - `loss=4.5602`
  - `iters=10.22`
  - `contr=0.397`
  - `conv_ok=100%`
  - `elapsed=6.830s`
  - `tps=13.91`
  - `mem/token=0B`

- `iter-dense-kv-quant`
  - `loss=4.5619`
  - `iters=8.09`
  - `contr=0.328`
  - `conv_ok=100%`
  - `elapsed=5.750s`
  - `tps=16.52`
  - `mem/token=400B`
  - `recall_top1=0.61`
  - `recall_cos=0.898`

## Interpretation

These results are useful precisely because they are isolated:

- `iter-dense` beats `slot` on raw sandbox TPS while matching loss and convergence
- adding slot-aware quantized KV improves both `slot` and `iter-dense` in this toy setup
- `iter-dense-kv-quant` is the strongest current case in this sandbox
- slot-aware quantized KV cuts memory/token to `400B` while preserving strong self-recall

This does **not** prove the main model should switch immediately.

It does show that:

1. the current main-runtime comparisons were heavily influenced by implementation maturity
2. explicit memory is not inherently doomed on cost
3. `slot + kv` is a real direction, not only `dense + kv`
4. slot-aware quantized token memory remains a serious direction worth deeper investment

## Recommended Next Steps

1. Add a task where memory retrieval must help solve the target, not only self-recall.
2. Compare slot-aware KV against a stricter token-local baseline on the same synthetic task.
3. Push the quantized path closer again to TurboQuant, for example with asymmetric bit budgets or explicit residual channel splits.
