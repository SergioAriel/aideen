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

The experimental path now supports two field modes:

- `block`: solve directly over `[B, K, D]`
- `slots`: project `[B, K, D] -> [B, S, D]`, solve over slots, then cross-read back to tokens

## Implemented Scaffold

Rust module:

- `aideen-backbone/src/block_deq_model.rs`

It introduces:

- `BlockDeqModel`
- `BlockTrainConfig`
- `BlockTrainMetrics`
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

The embedding table is also trainable through a block-level straight-through
latent gradient from the decoder. This gives the experimental path a real
token-representation learning surface while the full implicit DEQ adjoint is
still pending.

`DeqTransition` now has explicit trainable scalar parameters for the input
composition and causal mixer blend. The experimental training objective is local
fixed-point consistency:

```text
L_deq_residual = ||f_theta(Z*, X, h_prev, memory) - Z*||^2
```

`RecurrentStateUpdate` now has explicit trainable scalar parameters for
candidate/gate composition. The experimental local objective is to make the
inter-block recurrent state preserve the block summary:

```text
L_state = ||h_curr - pool(Z*)||^2
```

Memory reading and writing are separated:

- `use_memory`: controls whether fast associative retrieval conditions the DEQ.
- `use_fpm_memory`: controls whether slow FPM retrieval conditions the DEQ.
- `write_memory`: controls whether the solved block writes transition traces.

This keeps the staged plan measurable:

- stage 1: no memory
- stage 2: fast memory only
- stage 3: fast memory plus FPM

Memory projection is now explicit:

- `q = Wq[x, h_prev]`
- `key = Wk[h_prev, x, z*]`
- `value = Wv[z*, delta_h, delta_z]`

In this CPU scaffold, `Wq/Wk/Wv` are represented as trainable scalar projection
parameters rather than full dense matrices. This is intentional: it gives the
experimental path a measurable learned projection surface without pretending the
final GPU/backward implementation is done.

Retrieval now supports an experimental `top-k` cosine read with a minimum
similarity threshold, so memory can materialize as a weighted mixture of
plausible transition traces instead of a brittle top-1 jump. The default
remains `top_k=1` until this variant beats the current memory baseline.

The default value payload is `delta_h`, matching the plan invariant:

```text
key   = latent condition
value = useful latent transition
```

`value` is no longer normalized before storage. Only keys are normalized for
cosine retrieval. This preserves the magnitude of the latent transition, which
is required if the retrieved memory is supposed to materialize a state delta
rather than just indicate a direction.

Other experimental value modes remain available through
`AIDEEN_BLOCK_DEQ_VALUE_MODE`:

- `z`
- `delta_h`
- `z_delta`
- `z_delta_error`

Fast memory entries now carry metadata:

- `usage_count`
- `last_used_step`
- `surprise`
- `loss_improvement`
- `stability`
- age-derived eviction cost

Eviction is importance-based rather than FIFO. The score favors reused,
surprising, useful, stable traces and penalizes age. This implements the chat
requirement that fast memory should not just become a sequential cache.

The probe can measure memory utility by comparing the same block with and
without memory:

```text
memory_utility = loss_without_memory - loss_with_memory
```

It also logs DEQ ablation metrics:

- `deq_iter=with/without`
- `deq_iter_delta`
- `residual_delta`

The expected sign is:

```text
residual_delta < 0
```

when memory moves the solve closer to the same fixed-point field. If residual
improves but cross-entropy worsens, the memory is helping convergence while
injecting the wrong predictive transition.

Fast memory writes are utility-gated after a configurable warmup. Fusion gate
biases receive utility feedback, so harmful memory closes the gate instead of
remaining permanently injected.

FPM consolidation is also filtered and opt-in. It only consumes fast traces that
pass:

- minimum usage
- minimum positive utility
- minimum stability

The probe logs:

- `fast_usage`
- `fast_util`
- `key_sim`
- `fast_sim`
- `fpm_usage`
- `fpm_stab`
- `fpm_sim`
- `trans_cons`
- `mem_proj_loss`

These correspond to the chat's failure checks:

- if retrieval does not reduce loss, inspect whether K/V are wrong.
- if FPM worsens behavior, inspect contamination.
- if keys collapse, inspect `key_sim`.
- if memory is not predicting useful transitions, inspect `trans_cons`.

The training logic now lives in `BlockDeqModel::train_block_step`, not in the
probe binary. The probe is only a thin executable around that API.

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

1. Replace scalar fusion/state/transition parameters with full trainable projections.
2. Implement implicit/adjoint DEQ gradients instead of local finite-difference residual training.
3. Port the block DEQ solve to GPU over `[B, K, D]` or `[B, S, D]`.
4. Retire token-serial DEQ as default once block path trains with parity.
