# AIDEEN DEQ State Contracts

This experiment separates the AIDEEN path into explicit roles. The goal is not to discard existing pieces, but to make each place in the information flow measurable and replaceable.

## Effective Path

```text
tokens
  -> embedding
  -> DEQ solve:
       z_i
       -> intra_block_comm(z_i)
       -> state_context_adapter(state_in) conditions f_theta
       -> z_{i+1}
  -> z_star
  -> recurrent_readout(z_star, state_in)
  -> lm_head
  -> state_writer(z_star, state_in) -> state_out for next block
```

## Roles

### `--comm`: intra-block communication

Contract:

- Runs inside each DEQ iteration.
- Communicates between tokens inside the current block.
- Must not own persistent inter-block state.
- Current candidate: `rwkv_token_mix`.

### `state_context_adapter`

Contract:

- Reads persistent state once before the DEQ solve.
- Produces a cheap fixed context for `f_theta`.
- Applies `--state-scale` to the DEQ context read, not to the stored recurrent state.
- Current modes: `--state-context-mode additive|film`.

### `--state-backend`: recurrent readout + state writer

Contract:

- Runs after `z_star`, not inside every DEQ iteration.
- Reads `z_star` and `state_in` to produce a recurrent readout for logits.
- Writes `state_out` for the next block.
- Current candidate: `selective_kv`.

### `--state-output-mode`

Modes:

- `read_and_write`: backend readout feeds logits and backend writes next state.
- `write_only`: backend writes next state, but logits use `z_star` directly.

`write_only` is a diagnostic ablation. The current evidence says recurrent readout is functionally important, not disposable.

## Current Candidate Preset

`--aideen` expands to the current explicit candidate path:

```text
--comm rwkv_token_mix
--state-backend selective_kv
--state-context-mode film
--state-output-mode read_and_write
--selective-kv-decay-mode logit_mod
--selective-kv-decay-min 0.10
--selective-kv-decay-max 0.95
--scan-impl chunked
--scan-chunk-size 32
--z-star-aux-weight 0.025
--deq-beta 0.4
--state-scale 0.05
--batch-mode contiguous
--stream-advance seq_len
```

The global default remains simple and does not enable this path unless `--aideen` or equivalent flags are explicitly passed.

## Core Diagnostics

Important log fields:

```text
contract_state_context_adapter_rms
contract_recurrent_readout_delta_rms
contract_state_writer_active
path_deq_comm_delta_rms
path_state_injection_rms
path_post_backend_delta_rms
state_ratio_rms
selective_kv_decay_mean/min/max
selective_kv_write_mean/std/min/max/rms
selective_kv_value_rms
selective_kv_kv_write_rms
selective_kv_k_state_mean/min/max/rms
selective_kv_kv_state_rms
selective_kv_state_ratio_rms
selective_kv_receptance_mean/std/min/max
selective_kv_receptance_low_frac
selective_kv_receptance_high_frac
selective_kv_receptance_very_high_frac
selective_kv_read_to_state_ratio
```

## Readout Calibration

Stateful evaluation also reports a causal readout ablation:

```text
without_readout_loss
without_readout_ppl
readout_loss_gain = without_readout_loss - stateful_loss
```

Interpretation:

- `readout_loss_gain > 0`: recurrent readout is helping next-token prediction.
- `readout_loss_gain < 0`: recurrent readout is harmful and should be investigated before tuning capacity.
- Large `contract_recurrent_readout_delta_rms` is not a failure by itself. It becomes a failure only if the same evaluation shows low or negative `readout_loss_gain`.

This metric isolates the post-DEQ recurrent readout on the same `z_star`, state, batch, and targets. It does not change training dynamics or mutate recurrent state.

Position-bucket diagnostics are also reported during stateful evaluation:

```text
ce_pos_first/mid1/mid2/last
without_ce_pos_first/mid1/mid2/last
readout_gain_pos_first/mid1/mid2/last
readout_gain_pos_min/max
```

These fields measure whether recurrent readout helps uniformly across the block or mostly compensates late positions. If readout gain is concentrated at the end of the block, the intra-DEQ token communication is likely too weak for long within-block context.

## Current Calibration Status

Validated on `tinyshakespeare`, seed `0`, `d_model=128`, `seq_len=128`, `deq_iters=8`.

Stable preset choices:

```text
--comm rwkv_token_mix
--state-backend selective_kv
--state-context-mode film
--state-output-mode read_and_write
--selective-kv-decay-mode logit_mod
--state-context-read-norm rms
--state-scale 0.05
--scan-impl chunked
```

Calibration results:

- Recurrent readout is required. At 4000 steps, `readout_loss_gain` is strongly positive, so large `contract_recurrent_readout_delta_rms` is useful, not automatically harmful.
- Dynamic write gate is required. `--selective-kv-no-write-gate` reduces write saturation but loses validation quality and readout gain.
- Dynamic decay is required. `--selective-kv-fixed-decay` loses validation quality and readout gain relative to token-dependent decay.
- Local convolution is retained. `--selective-kv-no-local-conv` is slightly worse in early validation.
- FiLM state context is retained. Additive context is close but slightly worse and less expressive as a state-conditioned `f_theta`.
- `--state-scale 0.025`, `0.05`, and `0.10` are nearly equivalent at 1000 steps. The preset keeps `0.05` because it is the conservative calibrated context-injection scale.

Write-key mechanism:

```text
k = softplus(key(xk))
```

This replaced the previous `exp(clamp(raw, max=4.0))` write key after calibration showed persistent saturation at `exp(4) = 54.598...`. The new parameterization keeps write mass positive while removing exponential growth and the hard saturation ceiling.

Validation criteria:

- `selective_kv_write_max` should fall well below `54.598`.
- `selective_kv_state_ratio_rms` should not grow worse than the previous calibrated baseline.
- `eval_stateful_loss` should stay close to or improve on the previous `1.747` reference.
- `readout_loss_gain` should remain strongly positive, ideally above `1.0` by 4000 steps.

Seed `0`, 4000-step validation after the softplus change:

```text
eval_stateful_loss=1.7493
readout_loss_gain=+1.462321
selective_kv_write_max=11.450602
selective_kv_write_rms=0.979342
selective_kv_k_state_rms=1.348954
selective_kv_kv_state_rms=5.675190
selective_kv_state_ratio_rms=3.914723
```

Compared with the previous `exp(clamp(raw, max=4.0))` baseline, this removes the hard write saturation while preserving nearly the same stateful validation quality and recurrent readout gain.

## Rejected Probe: Ephemeral Causal Retention Comm

Hypothesis tested:

```text
The DEQ core might depend on post-DEQ readout because intra-DEQ communication lacks causal accumulated context.
```

Probe:

```text
--comm causal_retention_read
```

The probe implemented read-only normalized causal retention inside `--comm`, without `state_in`, without `state_out`, without persistent KV export, and without backend reuse. The backend still wrote memory only from final `z_star`.

Result at seed `0`, 1500 steps, compared against the same explicit additive-context setup with `--comm rwkv_token_mix`:

```text
baseline rwkv_token_mix:
  eval_stateful_loss=1.9535
  without_readout_loss=3.0380
  readout_loss_gain=+1.084460
  deq_residual=0.010130

causal_retention_read:
  eval_stateful_loss=1.9573
  without_readout_loss=3.3366
  readout_loss_gain=+1.379364
  deq_residual=0.007340
```

Classification:

- The probe improved fixed-point residual.
- It failed the targeted mechanism: `without_readout_loss` worsened and `readout_loss_gain` increased.
- It was removed from code to avoid accumulating rejected experiment branches.

Conclusion:

The issue is not solved by adding a simple normalized causal retention scratchpad inside `--comm`. If intra-DEQ communication remains suspect, the next design should not be this simple retention form. It should either preserve the proven RWKV token-mix path while improving how `z_star` is trained/read, or introduce a stronger communication mechanism with a clearer causal invariant and direct acceptance on `without_readout_loss`.

## Experimental: z_star Auxiliary Prediction Loss

Target failure:

```text
z_star is not predictive enough before recurrent readout.
```

Mechanism:

```text
main_loss = CE(lm_head(final_norm(z_for_logits)), target)
aux_loss  = CE(lm_head(final_norm(z_star)), target)
loss      = main_loss + z_star_aux_weight * aux_loss
```

This adds direct training pressure on the DEQ fixed point itself. It does not
change inference architecture, recurrent state semantics, or post-DEQ readout.

The option is explicitly opt-in:

```text
--z-star-aux-weight <float>
```

Default:

```text
--z-star-aux-weight 0.0
```

Seed `0`, 2000-step calibration with the AIDEEN preset:

```text
baseline:
  eval_stateful_loss=1.8550
  without_readout_loss=3.0266
  readout_loss_gain=+1.171573
  deq_residual=0.008275
  recurrent_readout_delta_rms=0.698280

z_star_aux_weight=0.025:
  eval_stateful_loss=1.8569
  without_readout_loss=2.4261
  readout_loss_gain=+0.569165
  deq_residual=0.009799
  recurrent_readout_delta_rms=0.641666

z_star_aux_weight=0.05:
  eval_stateful_loss=1.8607
  without_readout_loss=2.3542
  readout_loss_gain=+0.493491
  deq_residual=0.011168
  recurrent_readout_delta_rms=0.627230

z_star_aux_weight=0.1:
  eval_stateful_loss=1.8626
  without_readout_loss=2.2982
  readout_loss_gain=+0.435596
  deq_residual=0.013365
  recurrent_readout_delta_rms=0.614651
```

Classification:

- `0.025` is the best current tradeoff: it roughly halves `readout_loss_gain`
  with minimal impact on `eval_stateful_loss`.
- Higher weights continue improving `z_star` autonomy but start degrading
  stateful validation and fixed-point residual.
- Four-seed validation at 4000 steps confirms the mechanism:

```text
baseline avg:
  eval_stateful_loss=1.7449
  without_readout_loss=3.1492
  readout_loss_gain=+1.4043
  deq_residual=0.00808
  recurrent_readout_delta_rms=0.7419

z_star_aux_weight=0.025 avg:
  eval_stateful_loss=1.7419
  without_readout_loss=2.3701
  readout_loss_gain=+0.6282
  deq_residual=0.00960
  recurrent_readout_delta_rms=0.7022
```

- `0.025` is now part of the explicit `--aideen` preset.
- It is not a global default: the base command keeps `--z-star-aux-weight 0.0`.
- Longer 8000-step checks confirm that reduced readout dependence persists as
  training continues.

## Calibration: Selective-KV Decay Range

Target failure:

```text
The persistent selective-KV backend learned many channels with near-zero decay.
At 8000 steps, the previous AIDEEN range produced decay_low_frac ~= 0.37.
```

Structural rationale:

The recurrent state is intended to preserve useful cross-block context. A large
fraction of channels with decay `< 0.1` creates near-instant forgetting in those
channels, while the remaining channels still carry large state/read magnitudes.
The candidate range:

```text
--selective-kv-decay-min 0.10
--selective-kv-decay-max 0.95
```

removes the near-zero retention branch and slightly limits extreme high-retention
channels. This changes the retention invariant, not the readout amplitude.

8000-step validation, seeds `0/1`, with the AIDEEN preset:

```text
previous preset avg:
  eval_stateful_loss=1.6620
  without_readout_loss=2.3073
  readout_loss_gain=+0.6452
  deq_residual=0.01105
  recurrent_readout_delta_rms=0.7398
  selective_kv_state_ratio_rms=4.0272
  selective_kv_write_max=11.2293
  selective_kv_decay_low_frac=0.3735
  selective_kv_decay_high_frac=0.0923
  selective_kv_k_state_max=13.8336

decay range 0.10..0.95 avg:
  eval_stateful_loss=1.6542
  without_readout_loss=2.3036
  readout_loss_gain=+0.6494
  deq_residual=0.01094
  recurrent_readout_delta_rms=0.7385
  selective_kv_state_ratio_rms=3.9591
  selective_kv_write_max=10.6471
  selective_kv_decay_low_frac=0.0000
  selective_kv_decay_high_frac=0.0642
  selective_kv_k_state_max=11.8567
```

Classification:

- The decay range change is a partial-cause improvement.
- It improves validation loss, `state_ratio_rms`, `write_max`, `k_state_max`,
  and removes near-zero decay channels.
- It does not solve recurrent readout dependence: `readout_loss_gain` remains
  around `+0.65`.
- The change is now part of the explicit `--aideen` preset only. Global defaults
  remain unchanged.

## Pending Calibration: Selective-KV Receptance

Target failure:

```text
The recurrent readout gate remains very open in a substantial fraction of
channels/tokens. At 8000 steps, receptance_high_frac is around 0.25..0.27 and
receptance_very_high_frac is around 0.11..0.12.
```

Instrumentation and experimental controls:

```text
selective_kv_receptance_logit_mean
selective_kv_receptance_logit_std
selective_kv_receptance_logit_min
selective_kv_receptance_logit_max
--selective-kv-receptance-logit-scale <float>  # default 1.0
--selective-kv-receptance-logit-bias <float>   # default 0.0
```

These controls act at the read-gate logit before the sigmoid. Defaults preserve
the established behavior exactly. They are not part of the `--aideen` preset
until validated.

Validation target:

```text
receptance_high_frac lower
receptance_very_high_frac lower
state_ratio_rms stable or lower
readout_loss_gain not worse
eval_stateful_loss not worse
without_readout_loss not worse
```

Anti-patch check:

Do not accept a lower receptance fraction if it only suppresses the readout and
hurts stateful validation or `without_readout_loss`. A valid calibration should
reduce read-gate saturation while preserving useful recurrent readout.
