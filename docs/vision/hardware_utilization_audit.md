# AIDEEN Hardware Utilization Audit

Status: diagnostic branch `codex/hardware-utilization-audit`.
Scope: measure the current model/runtime without changing model equations, gradients, memory semantics, or default training behavior.

## Change Gate

1. Target failure mode

AIDEEN may be using current hardware inefficiently because the runtime still behaves like a dense Transformer-style window pipeline in places where the model philosophy wants active memory, selective banks/slots, and state carry.

2. Structural rationale

Before changing RAM/VRAM policy, kernel fusion, lazy memory, or selective routing, we need measurements from the current model path. The audit adds observability for phase time, estimated resident GPU buffers, CPU->GPU bytes, GPU internal copies, wait syncs, readbacks, and dense forward lower-bound bandwidth.

3. Anti-patch check

This is diagnostic-only. It does not alter forward/backward equations, routing, memory write policy, solver dynamics, or optimizer behavior. Measurements are emitted only when `AIDEEN_SYSTEM_COST_AUDIT=1`.

4. Validation plan

Run short controlled profiles over the same corpus and compare:

- `SYSTEM-COST`: phase wall time.
- `HW-AUDIT`: estimated GPU buffer residency, host upload bytes, GPU copy bytes, wait syncs, readbacks.
- `FORWARD-BW`: dense lower-bound bytes and implied bandwidth.
- TPS at epoch summary.

## Instrumentation Added

Files:

- `aideen-backbone/src/gpu_deq.rs`
- `aideen-backbone/src/gpu_embedding.rs`
- `aideen-backbone/src/gpu_lm_head.rs`
- `aideen-training-lab/src/trainer.rs`
- `aideen-training-lab/src/bin/train.rs`

New diagnostic outputs:

```text
[HOST-MEM]
[SYSTEM-COST]
[HW-AUDIT]
[FORWARD-BW]
```

`HW-AUDIT` fields:

- `gpu_buf_est`: estimated resident GPU buffer allocation for DEQ + LMHead + Embedding trainers.
- `deq`, `lm`, `emb`: component split of `gpu_buf_est`.
- `host_to_gpu`: known CPU-to-GPU writes for the step.
- `gpu_copy`: known GPU-to-GPU buffer copies for the step.
- `wait_syncs`: known forced wait synchronizations in the audited path.
- `readbacks`: known readback calls in the audited path.
- `tokens`, `batch`, `seq`: effective training shape.

Limitations:

- `gpu_buf_est` is an estimate from tracked WGPU buffers, not driver-level physical VRAM.
- `host_to_gpu` and `gpu_copy` count known hot-path transfers, not every internal driver movement.
- With `AIDEEN_SYSTEM_COST_WAIT=1`, forward timing includes a forced wait so timings reflect completed GPU work. Without it, phase times mostly measure enqueue cost.

## Runs

### ctx128 batch1

Command:

```bash
AIDEEN_MAX_CHUNKS=2 AIDEEN_TRAIN_SEED=42 AIDEEN_BATCH_SIZE=1 AIDEEN_CTX_LEN=128 AIDEEN_DEQ_TOKEN_CARRY=1 AIDEEN_ADJ_ITERS_OVERRIDE=2 AIDEEN_SYSTEM_COST_AUDIT=1 AIDEEN_SYSTEM_COST_WAIT=1 AIDEEN_PROGRESS_EVERY=0 AIDEEN_LOSS_READBACK_EVERY=1 cargo run --release --features wgpu -p aideen-training --bin train -- --file corpus_pretrain_minimal.txt --epochs 1 --save-every 0
```

Log: `logs/hardware/current_model_audit_ctx128_b1.log`

Observed:

```text
gpu_buf_est ~= 4.844 GiB
DEQ buffers ~= 4.151 GiB
LM buffers ~= 0.402 GiB
Embedding buffers ~= 0.291 GiB
forward ~= 753-873 ms/step after warmup shape
FORWARD-BW dense_lb ~= 6.254 GiB/step
TPS epoch ~= 69.1
```

Interpretation:

Forward dominates. LMHead, Picard, update, and embedding update are small compared with DEQ/FPM/Assoc forward under this short profile.

### ctx512 batch1

Command:

```bash
AIDEEN_MAX_CHUNKS=2 AIDEEN_TRAIN_SEED=42 AIDEEN_BATCH_SIZE=1 AIDEEN_CTX_LEN=512 AIDEEN_DEQ_TOKEN_CARRY=1 AIDEEN_ADJ_ITERS_OVERRIDE=2 AIDEEN_SYSTEM_COST_AUDIT=1 AIDEEN_SYSTEM_COST_WAIT=1 AIDEEN_PROGRESS_EVERY=0 AIDEEN_LOSS_READBACK_EVERY=1 cargo run --release --features wgpu -p aideen-training --bin train -- --file corpus_pretrain_minimal.txt --epochs 1 --save-every 0
```

Log: `logs/hardware/current_model_audit_ctx512_b1.log`

Observed:

```text
gpu_buf_est ~= 4.966 GiB
DEQ buffers ~= 4.273 GiB
LM buffers ~= 0.402 GiB
Embedding buffers ~= 0.291 GiB
forward ~= 2795-2989 ms/step
FORWARD-BW dense_lb ~= 25.017 GiB/step
TPS epoch ~= 106.1
```

Interpretation:

Longer context improves TPS versus ctx128, likely because GPU occupancy/launch amortization improves. However, forward remains overwhelmingly dominant and scales roughly with sequence length in dense lower-bound traffic.

### ctx512 batch2

Command:

```bash
AIDEEN_MAX_CHUNKS=2 AIDEEN_TRAIN_SEED=42 AIDEEN_BATCH_SIZE=2 AIDEEN_CTX_LEN=512 AIDEEN_DEQ_TOKEN_CARRY=1 AIDEEN_ADJ_ITERS_OVERRIDE=2 AIDEEN_SYSTEM_COST_AUDIT=1 AIDEEN_SYSTEM_COST_WAIT=1 AIDEEN_PROGRESS_EVERY=0 AIDEEN_LOSS_READBACK_EVERY=1 cargo run --release --features wgpu -p aideen-training --bin train -- --file corpus_pretrain_minimal.txt --epochs 1 --save-every 0
```

Log: `logs/hardware/current_model_audit_ctx512_b2.log`

Observed:

```text
gpu_buf_est ~= 5.157 GiB
DEQ buffers ~= 4.435 GiB
LM buffers ~= 0.427 GiB
Embedding buffers ~= 0.295 GiB
forward ~= 2900-3024 ms/step
FORWARD-BW dense_lb ~= 50.033 GiB/step
TPS epoch ~= 160.3
```

Interpretation:

Batch 2 improves TPS from ~106 to ~160, but not linearly. The forward pass still dominates. The implied dense lower-bound bandwidth improves versus batch1, which suggests better GPU utilization, but the runtime remains forward/memory-traffic bound.

## Current Diagnosis

The current hardware bottleneck is not RAM pressure in the active training window. The host active token window is tiny compared with GPU buffers. The expensive footprint is GPU-resident model/runtime state, especially DEQ/FPM/Assoc buffers.

The main misuse pattern is:

```text
AIDEEN memory path is still being executed largely as dense per-token/per-slot/per-projection work.
```

This is the current mismatch with the intended model philosophy:

```text
desired: active memory + selective banks/slots + carry/refinement
current: dense forward traffic across every token window
```

## Immediate Technical Implications

1. LMHead is not the current bottleneck in these profiles.
2. Host RAM for active token windows is not the current bottleneck.
3. GPU buffer footprint is already several GiB before scaling banks/slots aggressively.
4. Increasing ctx_len can improve TPS by amortizing overhead, but forward cost still scales heavily.
5. Increasing batch improves throughput but increases GPU residency and dense traffic.
6. The next optimization target should be selective DEQ/FPM/Assoc execution, not lazy document storage yet.

## Next Measurements

- Run profiles with FPM disabled/enabled to split DEQ clean cost from memory cost.
- Run profiles with different `AIDEEN_ASSOC_BANKS` and `AIDEEN_H_SLOTS` to map residency and throughput scaling.
- Add dispatch-count instrumentation if kernel launch overhead remains suspicious.
- Measure with `AIDEEN_SYSTEM_COST_WAIT=0` only to identify enqueue overhead, not true GPU execution time.
- Add a persistent CSV writer for hardware audit once fields stabilize.

