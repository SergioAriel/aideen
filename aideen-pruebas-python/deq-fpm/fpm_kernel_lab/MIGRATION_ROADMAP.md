# FPM WGSL Migration Roadmap

This roadmap tracks the current AIDEEN FPM Rust/WGSL migration state. Python remains the oracle until each migrated path passes deterministic fixture validation.

## Phase 1: Forward (Complete)

- [x] `erf` / exact-like GELU candidate validated against PyTorch for the accepted f32 approximation.
- [x] FPM memory scan forward: `u, proposal, context, memory_boundary -> read_seq, memory_seq`.
- [x] Proposal network forward.
- [x] Context precompute forward.
- [x] Core iteration forward.
- [x] DEQ fixed-point solve forward with lowest-residual return semantics.
- [x] Logits + final RMSNorm forward.
- [x] Cross-entropy loss forward.
- [x] Integrated `tokens -> proposal -> context -> solve -> logits -> loss` forward matrix.
- [x] Integrated forward modes: `eval`, `phantom_1`, `phantom_k` validation references.
- [x] `ift_picard` runner mode recognized and intentionally blocked until actual adjoint kernels exist.

## Phase 2: Backward (Partial)

- [x] Cross-entropy gradient: `grad_logits = (softmax - one_hot) / token_count`.
- [x] Logits head + final RMSNorm backward.
- [x] Core backward oracle fixture exported from PyTorch autograd.
- [x] Core `u_next` local backward: gradients for `u`, `raw`, `memory_read`, `h_mean`, lambda/scale logits, dynamic channel scale weight/bias.
- [ ] Refine MLP backward.
- [ ] Core `h` branch/RMS backward.
- [ ] Core projection/depthwise backward.
- [ ] Memory scan backward.
- [ ] Full `ResidualCoordinateCore.forward` backward against `export_core_backward_fixture.py`.
- [ ] Full `phantom_1` training backward path.
- [ ] `phantom_k` experimental backward path.
- [ ] IFT/Picard adjoint path, experimental and not required for faithful `phantom_1` migration.

## Phase 3: Optimizer

- [ ] Parameter layout inventory for optimizer state.
- [ ] AdamW update kernels.
- [ ] Weight decay.
- [ ] Learning rate schedule equivalence.
- [ ] Gradient clipping equivalence.

## Phase 4: Trainer Integration

- [ ] Python batcher/DataLoader equivalence.
- [ ] Rust/WGSL training loop behind explicit experimental switch.
- [ ] Checkpoint read/write compatibility.
- [ ] End-to-end training metrics comparison vs Python baseline.
- [ ] Long-run stability comparison: loss, target_prob/top1, DEQ residual, `u_to_proposal_ratio`, memory metrics, TPS.

## Current Default Contract

- Faithful training migration default: `phantom_1`.
- `phantom_k`: available only as explicit experimental mode.
- `ift_picard`: reserved, not active, not a substitute for `phantom_1`.
- Do not change AIDEEN equations/defaults during kernel migration.

## Known Correctness-First Bottlenecks

- `core_unext_backward` is intentionally naive and slow at realistic shape because each element recomputes reductions. Keep it as a correctness kernel until downstream composed backward validates.
- Optimization is allowed only after equivalence is already proven, unless optimization is required to make validation feasible.
