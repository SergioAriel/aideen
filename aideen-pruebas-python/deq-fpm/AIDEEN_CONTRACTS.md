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
  -> optional post_deq_input preparation
  -> post_deq_readout(..., state_in)
  -> lm_head
  -> state_writer(..., state_in) -> state_out for next block
```

## Roles

### `--comm`: intra-block communication

Contract:

- Runs inside each DEQ iteration.
- Communicates between tokens inside the current block.
- Must not own persistent inter-block state.
- Current default candidate: `predictive_kv_mix`.
- Faster baseline: `rwkv_token_mix` through `--aideen-fast`.

### `state_context_adapter`

Contract:

- Reads persistent state once before the DEQ solve.
- Produces a cheap fixed context for `f_theta`.
- Applies `--state-scale` to the DEQ context read, not to the stored recurrent state.
- Current modes: `--state-context-mode additive|film`.

### `post_deq_readout`

Contract:

- Runs after `z_star`, not inside every DEQ iteration.
- Transforms the fixed point into the representation consumed by `lm_head`.
- May read `state_in`, but must be audited separately from recurrent state gain.
- `--post-deq-input comm` feeds `communication(z_star)` to the backend.
- `--post-deq-input z_star` feeds `z_star` directly to the backend.
- `--post-deq-input adapter` feeds a dedicated backend-facing adapter output to the backend.
- Current implementation uses `--state-backend selective_kv` in readout mode.

### `state_writer`

Contract:

- Runs after `z_star`, not inside every DEQ iteration.
- Uses the same `--post-deq-input` representation as the readout path.
- Writes `state_out` for the next block.
- Must be evaluated by the additional gain from real recurrent state over zero state.
- Current implementation uses `--state-backend selective_kv` in writer mode.

### `--state-backend`

Contract:

- Provides the implementation used by `post_deq_readout` and `state_writer`.
- Does not run inside the DEQ fixed-point iterations.
- Current candidate: `selective_kv`.

### `--state-output-mode`

Modes:

- `read_and_write`: backend readout feeds logits and backend writes next state.
- `write_only`: backend writes next state, but logits use `z_star` directly.

`write_only` is a diagnostic ablation. The current evidence says recurrent readout is functionally important, not disposable.

## Current Candidate Preset

`--aideen` expands to the current validated candidate path:

```text
--comm predictive_kv_mix
--stateless-kv-output-scale-init -1.5
--state-backend selective_kv
--state-context-mode film
--state-output-mode read_and_write
--post-deq-input adapter
--post-deq-adapter predictive_kv
--deq-core-predictive-conv
--deq-core-predictive-kernel-size 3
--deq-core-predictive-scale-init -1.5
--deq-core-kv-readout
--deq-core-kv-readout-scale-init -0.25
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

`--aideen-v2` is retained as an alias for this current default so existing run
commands remain reproducible.

`--aideen-fast` keeps the previous faster baseline:

```text
--comm rwkv_token_mix
--post-deq-input comm
--post-deq-adapter identity
same selective_kv backend/state/decay/aux preset as --aideen, without the
core KV readout or predictive-conv additions.
```

The global default remains simple and does not enable this path unless `--aideen` or equivalent flags are explicitly passed.

## Core Diagnostics

Important log fields:

```text
contract_state_context_adapter_rms
contract_recurrent_readout_delta_rms
contract_post_deq_readout_delta_rms
contract_post_deq_readout_active
contract_state_writer_active
contract_state_writer_backend_calls
path_deq_comm_delta_rms
path_state_injection_rms
path_post_backend_delta_rms
path_post_deq_readout_input_rms
path_post_deq_readout_out_rms
path_post_deq_readout_delta_rms
path_post_deq_readout_delta_to_z_star
path_post_deq_readout_delta_to_input
path_post_deq_readout_total_delta_to_z_star
path_deq_core_kv_readout_active
path_deq_core_kv_readout_delta_rms
path_deq_core_kv_readout_delta_to_h
path_deq_core_kv_readout_scale
path_deq_predictive_conv_active
path_deq_predictive_conv_delta_rms
path_deq_predictive_conv_delta_to_h
path_deq_predictive_conv_scale
state_ratio_rms
comm_predictive_kv_decay_mean/min/max/std
comm_predictive_kv_decay_low_frac
comm_predictive_kv_decay_high_frac
comm_predictive_kv_decay_mean_pos_first/mid1/mid2/last
comm_predictive_kv_decay_low_frac_pos_first/mid1/mid2/last
comm_predictive_kv_write_mean_pos_first/mid1/mid2/last
comm_predictive_kv_receptance_mean_pos_first/mid1/mid2/last
comm_predictive_kv_k_mass_mean_pos_first/mid1/mid2/last
post_deq_adapter_predictive_kv_delta_rms
post_deq_adapter_predictive_kv_delta_to_z
post_deq_adapter_predictive_kv_read_rms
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
post_comm_only_loss
post_comm_only_ppl
zero_state_readout_loss
zero_state_readout_ppl
readout_loss_gain = without_readout_loss - stateful_loss
post_comm_gain = without_readout_loss - post_comm_only_loss
zero_state_backend_gain = post_comm_only_loss - zero_state_readout_loss
backend_transform_gain = without_readout_loss - zero_state_readout_loss
recurrent_state_gain = zero_state_readout_loss - stateful_loss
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

Backend causality diagnostics separate two causes of `readout_loss_gain`:

```text
backend_transform_gain
  improvement from applying post-DEQ communication plus backend with zero recurrent state.

post_comm_gain
  improvement from applying communication(z*) before the backend.

zero_state_backend_gain
  additional improvement from applying the backend readout with zero recurrent state.

recurrent_state_gain
  additional improvement from using the real recurrent state.
```

Interpretation:

```text
If recurrent_state_gain dominates:
  the backend is acting as useful memory across blocks.

If backend_transform_gain dominates:
  inspect post_comm_gain vs zero_state_backend_gain to identify which readout
  submechanism is acting as the extra post-DEQ transformation layer.

If both contribute:
  the backend is both a readout transform and recurrent memory; tune only after
  deciding which role should stay post-DEQ and which role should move into
  f_theta/comm.
```

## Current Calibration Status

Validated on `tinyshakespeare` and a 50MB FineWeb-Edu slice, `d_model=128`, `seq_len=128`, `deq_iters=8`.

Current default preset choices:

```text
--comm stateless_kv_read
--stateless-kv-output-scale-init -1.5
--state-backend selective_kv
--state-context-mode film
--state-output-mode read_and_write
--selective-kv-decay-mode logit_mod
--selective-kv-decay-min 0.10
--selective-kv-decay-max 0.95
--z-star-aux-weight 0.025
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
- `readout_loss_gain` should remain positive but bounded; lower is healthier when `eval_stateful_loss` and `without_readout_loss` both improve.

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

## Experimental: `comm(z_star)` Auxiliary Loss

Target failure:

```text
The DEQ fixed point is directly supervised, but the prepared post-DEQ
communication signal can still remain under-trained relative to the recurrent
backend readout.
```

Mechanism:

```text
comm_z   = communication(z_star)
aux_loss = CE(lm_head(final_norm(comm_z)), target)
loss     = main_loss + z_star_aux_weight * z_star_aux_loss
         + comm_aux_weight * aux_loss
```

Structural rationale:

This pressures the same stateless communication path used inside `f_theta` and
optionally before post-DEQ readout. It tests whether the intra-DEQ communication
output can become more predictive without moving the persistent backend into the
fixed-point loop.

Contract:

- `--comm-aux-weight` defaults to `0.0`.
- It is not part of `--aideen`.
- It does not change `deq_iters`.
- It does not change recurrent state writing.
- It does not move `state_backend` into `f_theta`.
- It does not change post-DEQ readout equations.

Priority:

```text
Do not treat comm_aux as the next architectural fix.
First test a real intra-DEQ communication mechanism inside `--comm`.
Use comm_aux only as a diagnostic/calibration tool if the architectural
communication mechanism does not sufficiently improve z*/comm predictivity.
```

Reason:

`comm_aux` can prove that `communication(z_star)` is trainable, but it is a
training pressure rather than a new fixed-point mechanism. The preferred fix for
weak z* predictivity is a stronger stateless intra-DEQ communication path, not
an auxiliary loss becoming the default.

Anti-patch check:

This is not accepted just because training loss goes down. It is valid only if
it improves the mechanism it targets:

```text
post_comm_only_loss lower
without_readout_loss lower
readout_loss_gain lower
eval_stateful_loss stable or better
deq_residual stable
```

If it only improves `main_loss` while keeping backend dependency high, it is a
training patch and should not become default behavior.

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

## Rejected Experiment: Stronger Cheap State Coupling

Target failure:

```text
Core ablations show that post-DEQ recurrent readout is essential. Removing it
or using write_only raises eval_stateful loss from ~1.73 to ~1.94 and increases
DEQ residual from ~0.0095 to ~0.061.
```

This means the backend is not disposable. However, the established path remains
post-DEQ-heavy: the backend readout delta is much larger than the state signal
injected into the DEQ core.

Rejected mode:

```text
--state-context-mode film_value
--state-context-value-scale <float>  # default 0.1
```

Mechanism:

```text
h = film(z_part, x_part, state_context)
  + value_scale * tanh(state_proj(norm_state(state_context)))
```

This keeps the backend scan out of the fixed-point loop. It only adds a cheap,
bounded state value branch to `f_theta`, so the previous block state can influence
`z*` more directly.

Validation result:

```text
film avg:
  eval_stateful=1.72885
  without_readout=2.36375
  readout_gain=0.63487
  deq_residual=0.00947

film_value avg:
  eval_stateful=1.73005
  without_readout=2.36740
  readout_gain=0.63731
  deq_residual=0.00951
```

Anti-patch check:

`film_value` activated the extra branch and reduced some internal state-ratio
metrics, but it worsened stateful validation, `without_readout_loss`, readout
gain, and DEQ residual. This means the branch mainly injected more state signal
without correcting the predictive fixed-point bottleneck. The code path was
removed to keep the model surface clean.

## Experimental: Intra-DEQ Block Communication

Target failure:

```text
The accepted AIDEEN path still shows a large gap between z* alone and the
post-DEQ recurrent readout:

without_readout_loss ~= 2.30..2.38
eval_stateful_loss   ~= 1.65..1.75
readout_loss_gain    ~= 0.63..0.65
```

The backend is useful, but this gap means the fixed point is not yet carrying
enough predictive information before recurrent readout.

Structural hypothesis:

```text
rwkv_token_mix is a local intra-DEQ communication path:
  token_t reads token_t and token_{t-1}

selective_kv is a strong post-DEQ recurrent backend:
  z* -> recurrent KV read/write -> logits + state_out
```

The mismatch can make the backend carry most of the temporal burden. The next
architectural test is not to move the backend into every DEQ iteration. It is to
strengthen `--comm` while preserving the contract:

```text
--comm           = stateless intra-block causal communication inside f_theta
--state-backend  = persistent recurrent readout/write after z*
```

New experimental `--comm` variant:

```text
stateless_kv_read
  Selective-KV-compatible causal block read.
  Uses the same write/value/receptance/decay semantics as selective_kv,
  but starts from an empty per-forward scan state and exports no state.
```

This module is stateless across blocks. It owns no `state_in`, no `state_out`,
and no persistent memory. It is intentionally shaped around `selective_kv` so
the DEQ core and the post-DEQ backend speak the same KV-read language without
duplicating persistent memory inside the fixed-point solve.

New experimental follow-up:

```text
predictive_kv_mix
  Stateless predictive intra-DEQ communication.
  Combines:
    local token mix over token t/t-1
    causal selective-KV block read over 0..t
    branch gates for local/read mixture
  Exports no state and reads no persistent state.
```

Target failure:

```text
stateless_kv_read improved the comm/backend language match, but the post-DEQ
backend can still carry too much predictive burden.
```

Structural rationale:

`predictive_kv_mix` keeps the valid separation:

```text
DEQ:
  z_i -> stateless local + causal KV communication -> z_{i+1}

Post-DEQ:
  z_star or communication(z_star) -> persistent backend -> logits/state_out
```

It moves only a stronger stateless causal communication mechanism into
`f_theta`. It does not move recurrent memory, `state_in`, `state_out`, or the
backend writer into the fixed-point loop.

Anti-patch check:

This is a real architectural candidate only if it improves fixed-point
predictivity, not merely the final readout:

```text
without_readout_loss lower
post_comm_only_loss lower
readout_loss_gain lower
contract_readout_delta_to_comm_delta lower
eval_stateful_loss stable or lower
deq_residual stable
tok/sec acceptable relative to stateless_kv_read
```

Calibration control:

```text
--stateless-kv-output-scale-init <float>  # default -2.0
```

This controls only the stateless comm residual scale. It is intentionally
separate from `--selective-kv-output-scale-init` because the intra-DEQ read and
the post-DEQ recurrent readout are different paths and should not be calibrated
with one shared knob.

Anti-patch check:

This is not accepted merely because full loss improves. A valid intra-DEQ
communication improvement should reduce the dependency on post-DEQ readout:

```text
without_readout_loss lower
readout_loss_gain lower
deq_residual stable or lower
eval_stateful_loss stable or lower
tok/sec not catastrophically worse
```

If a variant improves `eval_stateful_loss` but keeps `readout_loss_gain` high,
it is acting mainly as a better frontend for the backend, not fixing the
fixed-point communication bottleneck.

Validated candidate:

```text
--aideen

Alias:
  --aideen-v2

Fast baseline:
  --aideen-fast

Equivalent core settings:
  --comm stateless_kv_read
  --stateless-kv-output-scale-init -1.5
  --state-backend selective_kv
  --state-context-mode film
  --state-output-mode read_and_write
  --selective-kv-decay-mode logit_mod
  --selective-kv-decay-min 0.10
  --selective-kv-decay-max 0.95
  --z-star-aux-weight 0.025
  --state-context-read-norm rms
  --scan-impl chunked
  --scan-chunk-size 32
  --deq-beta 0.4
  --state-scale 0.05
```

Validation, TinyShakespeare, 4000 steps, seeds 0/1/2:

```text
rwkv_token_mix:
  eval_stateful_avg   1.734767
  without_readout_avg 2.362367
  readout_gain_avg    0.627585
  deq_residual_avg    0.009439
  readout_delta_avg   0.697089
  state_ratio_avg     3.576078
  tok/sec_avg         9417.9

stateless_kv_read scale -1.5:
  eval_stateful_avg   1.701567
  without_readout_avg 2.192400
  readout_gain_avg    0.490817
  deq_residual_avg    0.010530
  readout_delta_avg   0.630768
  state_ratio_avg     2.984974
  tok/sec_avg         3976.1
```

Longer validation, TinyShakespeare, 16000 steps, seeds 0/1:

```text
aideen v1:
  comm                 rwkv_token_mix
  eval_stateful_avg    1.608450
  without_readout_avg  2.219450
  readout_gain_avg     0.610959
  deq_residual_avg     0.013539
  state_ratio_avg      3.635534
  tok/sec_avg          9997.1

aideen-v2 scale -1.75:
  comm                 stateless_kv_read
  eval_stateful_avg    1.568200
  without_readout_avg  2.021350
  readout_gain_avg     0.453133
  deq_residual_avg     0.013607
  state_ratio_avg      3.279265
  tok/sec_avg          3942.0

aideen-v2 scale -1.50:
  comm                 stateless_kv_read
  eval_stateful_avg    1.559300
  without_readout_avg  1.999650
  readout_gain_avg     0.440349
  deq_residual_avg     0.013989
  state_ratio_avg      3.184417
  tok/sec_avg          3950.1

aideen-v2 scale -1.25:
  comm                 stateless_kv_read
  eval_stateful_avg    1.564500
  without_readout_avg  1.988800
  readout_gain_avg     0.424290
  deq_residual_avg     0.015123
  state_ratio_avg      3.182625
  tok/sec_avg          3621.9
```

Validation, FineWeb-Edu 50MB corpus, 16000 steps, seeds 0/1:

```text
aideen v1 / aideen-fast:
  comm                                  rwkv_token_mix
  eval_stateful_avg                     1.642700
  without_readout_avg                   2.312600
  readout_gain_avg                      0.669852
  readout_gain_frac_without_avg         0.289655
  readout_gain_frac_loss_avg            0.407767
  deq_residual_avg                      0.012143
  path_deq_comm_delta_to_z_star_avg     0.330080
  path_post_backend_delta_to_z_star_avg 0.793972
  contract_readout_to_comm_delta_avg    2.405741
  state_ratio_avg                       3.344523
  tok/sec_avg                           6881.5

aideen v2 / aideen:
  comm                                  stateless_kv_read
  eval_stateful_avg                     1.555600
  without_readout_avg                   2.063250
  readout_gain_avg                      0.507641
  readout_gain_frac_without_avg         0.246038
  readout_gain_frac_loss_avg            0.326328
  deq_residual_avg                      0.013873
  path_deq_comm_delta_to_z_star_avg     0.510657
  path_post_backend_delta_to_z_star_avg 0.759035
  contract_readout_to_comm_delta_avg    1.486555
  state_ratio_avg                       2.976903
  tok/sec_avg                           2867.1
```

Decision:

```text
Promote stateless_kv_read scale -1.5 to --aideen.
Keep --aideen-v2 as an alias for reproducibility.
Keep the previous rwkv_token_mix path as --aideen-fast.
```

Scale `-1.50` is the best current balance:

```text
best average eval_stateful
large reduction in without_readout and readout_gain versus v1
small DEQ residual increase versus v1
better throughput than -1.25
less weak than -1.75 on readout dependence
```

Classification:

```text
stateless_kv_read scale -1.5 = default validated architecture candidate
rwkv_token_mix                  = faster baseline for throughput comparisons
```

The cost is throughput and a small DEQ residual increase. Do not optimize speed
or change solver structure before the decay/readout diagnostics are understood.

## Backend Dependence Audit

AIDEEN should not aim for zero backend dependence. The external backend is part
of the architecture: it stores and reads recurrent information across blocks.
The failure mode is different:

```text
healthy dependence:
  z* is already predictive
  backend adds stable recurrent context
  readout_gain is positive but bounded
  gain does not grow with steps or corpus difficulty

unhealthy dependence:
  z* is weak without backend
  backend rescues most of the loss
  readout_gain grows with training
  backend delta dominates z* or the intra-DEQ communication delta
```

Audit fields added for this distinction:

```text
readout_gain_frac_without
  readout_loss_gain / without_readout_loss

readout_gain_frac_loss
  readout_loss_gain / eval_stateful_loss

readout_gain_pos_spread
  max positional readout gain - min positional readout gain

readout_gain_pos_last_minus_first
  whether backend help concentrates toward the end of the block

path_deq_comm_delta_to_z_star
  intra-DEQ communication delta normalized by z* RMS

path_post_backend_delta_to_z_star
  post-DEQ backend delta normalized by z* RMS

path_post_backend_delta_to_comm
  post-DEQ backend delta normalized by post-comm RMS

contract_readout_delta_to_z_star
  same backend dependence ratio under contract naming

contract_readout_delta_to_comm_delta
  backend delta compared to intra-DEQ communication delta
```

Interpretation:

```text
If eval improves and readout_gain_frac decreases:
  backend dependence is becoming healthier.

If eval improves but readout_gain_frac or backend_delta_to_z_star grows:
  backend may be rescuing a weak fixed point.

If positional spread is high:
  inspect whether memory helps only boundary/late-block positions.
```

These are measurement-only diagnostics. They do not change model behavior.

## Next-Token Predictability Audit

Loss remains the primary language-model metric. The next-token predictability
audit adds interpretable ranking/probability diagnostics:

```text
top1
top5
top10
target_prob
target_rank
```

Logged for:

```text
eval_random_*
eval_stateful_*
eval_stateful_without_readout_*
eval_stateful_post_comm_only_*
eval_stateful_zero_state_readout_*
```

Purpose:

```text
If loss improves but top-k does not:
  the model is mainly recalibrating probabilities.

If top-k improves but loss does not:
  the target enters the shortlist, but calibration/confidence remains weak.

If backend improves top-k much more than z*/comm:
  the readout is changing candidate selection, not only probability calibration.
```

This is a measurement-only change. It does not alter training, architecture,
state writing, DEQ iterations, or defaults.

## External Baseline: nanoGPT

`nanogpt-baseline.py` is an external byte-level Transformer baseline for AIDEEN
comparisons. It is intentionally separate from `aideen-model.py`.

Protocol:

```text
same corpus
same byte-level vocab=256
same train/val split
same batch_size
same seq_len
same tokens processed
report params_total
report tok/sec
report eval_random loss/top-k
optionally report eval_contiguous loss/top-k
```

Interpretation:

```text
If nanoGPT wins in both loss and tok/sec:
  AIDEEN still needs a concrete advantage condition.

If AIDEEN approaches loss but loses tok/sec:
  evaluate streaming/stateful/context-limited conditions.

If AIDEEN wins any recurrent/streaming condition:
  that becomes the architectural justification to investigate scaling.
```

## Intra-Block Comm Position Audit

`stateless_kv_read` is causal inside the block: early tokens have little
available past context while late tokens have much more. Aggregating over
`B,T,D` can hide whether a decay/read/write pattern is global or position-driven.

Position-bucket comm fields split the sequence axis into four buckets:

```text
first, mid1, mid2, last
```

Important fields:

```text
comm_stateless_kv_decay_low_frac_pos_*
comm_stateless_kv_decay_mean_pos_*
comm_stateless_kv_write_mean_pos_*
comm_stateless_kv_receptance_mean_pos_*
comm_stateless_kv_k_mass_mean_pos_*
```

Interpretation:

```text
If low decay is high mainly in first:
  the comm may be compensating for missing past context at the block boundary.

If low decay rises uniformly across positions:
  the comm is learning short-retention channels, not just a boundary artifact.

If write/receptance also collapse where low decay is high:
  the path may be suppressing information there.

If write/receptance remain active while decay is low:
  the path is still selecting information, but prefers short-range reads.
```

## DEQ Depth Ablation

`--deq-iters 0` is an explicit measurement mode, not a production default.
It bypasses the fixed-point solver and uses the embedded block representation
`x_b` as `z_star` before the same post-DEQ readout/state-writer path.

This is intentionally different from returning the zero warm start: the goal is
to compare representation depth while keeping the readout/backend path constant.

Interpretation:

```text
deq_iters=0:
  embed -> post_deq_readout -> lm_head

deq_iters=1/4/8:
  embed -> DEQ(intra_block_comm + state_context_adapter) -> post_deq_readout -> lm_head
```

Key fields:

```text
deq_bypass
deq_nstep
without_readout_loss
post_comm_only_loss
zero_state_readout_loss
readout_loss_gain
eval_stateful_loss
deq_residual
```

Decision logic:

```text
If deq_iters=0 is close to deq_iters=8:
  the post-DEQ readout/backend is doing most of the predictive work.

If increasing deq_iters lowers without_readout_loss and readout_gain:
  the fixed-point core is becoming more predictive before readout.

If increasing deq_iters improves eval_stateful but readout_gain stays high:
  the DEQ may be preparing features for the readout rather than becoming
  independently predictive.
```

## Post-DEQ Input Ablation

The backend/readout currently remains outside the DEQ fixed-point solver.
There is no supported backend-in-core mode. This preserves the separation:

```text
DEQ:
  z_i -> intra_block_comm(z_i) -> z_{i+1}

Post-DEQ:
  z_star or communication(z_star) -> backend readout/state writer
```

Use `--post-deq-input` to test whether the post-DEQ backend should consume
`z_star` directly or a prepared post-DEQ communication signal:

```text
--post-deq-input comm
  z_star -> communication(z_star) -> backend
  current validated preset behavior

--post-deq-input z_star
  z_star -> backend
  backend-only readout without an extra post-DEQ communication pass
```

Decision logic:

```text
If z_star matches comm:
  the extra post-DEQ communication pass is not necessary.

If comm remains better:
  communication(z_star) is part of the post-DEQ readout, not an accidental
  duplicate. Keep it explicit and avoid calling it backend-only.
```
