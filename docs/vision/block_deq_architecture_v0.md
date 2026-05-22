# Block DEQ Architecture V0

Date: 2026-05-22
Branch: feature/assoc-transition-memory-v0

## Decision

The target architecture is no longer a DEQ that resolves one token at a time as the main computation unit.

Target shape:

- `X_block`: `[B, K, D]`
- `h_prev`: `[B, D]`
- `memory`: `[B, K, D]`
- `Z`: `[B, K, D]` or future slot field `[B, S, D]`

The DEQ solves a block/state field:

```text
Z* = f_theta(Z*, X_block, h_prev, memory)
```

`h_curr` is recurrent between blocks, not between tokens.

## Implemented Scaffold

Rust module:

- `aideen-backbone/src/block_deq_model.rs`

It introduces:

- `BlockDeqModel`
- `BlockDeq`
- `DeqTransition`
- `CausalMixer`
- `FastAssociativeMemory`
- `SlowFpmMemory`
- `MemoryFusion`
- `RecurrentStateUpdate`
- `Decoder`

Training probe:

- `cargo run -p aideen-training --bin block_deq_probe --release`

The probe processes full blocks `[B, K]`, emits logits `[B, K, vocab]`, updates `h_curr` once per block, and logs:

- block next-token loss
- post-update decoder loss when `AIDEEN_BLOCK_DEQ_TRAIN_DECODER=1`
- DEQ iterations
- DEQ residual
- fast/FPM gate means
- `h_curr` RMS

The decoder is now an explicit trainable parameter surface:

- `Decoder.weight`: `[vocab, D]`
- `Decoder.bias`: `[vocab]`
- gradient: block cross-entropy over every `[B, K]` target

This is the first validated backward path for the block architecture. It does not yet claim full implicit DEQ/backbone training; that remains a separate migration step.

## Anti-Requirement

Do not extend the legacy architecture by adding more logic to this pattern:

```text
for token in seq:
    z_t = deq(token_t, h_prev)
    h_prev = z_t
```

That path remains only as legacy GPU/training infrastructure until the block DEQ path has forward/backward/training parity.

## Migration Notes

The old GPU shader path is still present because it owns current training/backward/Picard machinery. It should not be considered the target architecture.

Next migration steps:

1. Add trainable parameter containers for embedding, fusion, state update, and DEQ transition.
2. Implement block-level backward through those components, then implicit/adjoint DEQ gradients.
3. Port the block DEQ solve to GPU over `[B, K, D]` or `[B, S, D]`.
4. Retire token-serial DEQ as default once block path trains with parity.
