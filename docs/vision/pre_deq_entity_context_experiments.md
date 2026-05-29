# Pre-DEQ Entity Context Experiments

## Root-cause change gate

Target failure mode:
FPM can look inactive or unhelpful when the token representation entering the DEQ has no explicit token-group structure. At K=32 the FPM gate was effectively closed (`gate_mean ~= 0.003`), while `residual_competitive_entity` still improved CE versus raw input. That means the current bottleneck is not only FPM routing; part of the gain comes from better pre-DEQ token representability.

Structural rationale:
The pre-DEQ entity path changes the input to the attractor before memory/FPM acts. It groups token embeddings into a small set of competitive entity summaries and feeds a bounded residual back into each token:

```text
x_ctx[t] = x[t] + alpha_entity * bounded(entity_readback[t] - x[t])
```

`residual_relation_entity` changes the routing features used to form those groups:

```text
relation[t] = w_x*x[t] + w_prev*(x[t]-x[t-1]) + w_next*(x[t+1]-x[t]) + w_block*block_summary
```

`residual_learned_relation_entity` keeps the same structure but learns `w_x`, `w_prev`, `w_next`, and `w_block` with finite-difference CE feedback. This tests whether the representation should learn which relation signal defines useful token groups, instead of relying on fixed hand weights.

Anti-patch check:
This is not intended to hide FPM failure by gating or scaling it. The change acts before DEQ and before memory projection, where the representability issue originates. It is experimental because learned relation weights can still overfit the benchmark profile; it only graduates if it improves CE and preserves sensible entity geometry across K/seeds without depending on a narrow setting.

Validation plan:
Compare raw, fixed competitive entity, fixed relation entity, and learned relation entity with the same FPM settings. Phase is promising if learned relation improves `avg_loss` over fixed relation or at least matches it while improving entity geometry. It is rejected if it worsens `avg_loss` or collapses grouping (`top1` too close to 1.0 with no CE gain). FPM should be interpreted separately via `utility_avg`, `gate_mean_avg`, and `ce_gain_no_fpm`.

## Current status

Validated observations:

- K=8/2000: `residual_competitive_entity` strongly beats raw and also improves FPM utility.
- K=16/2000: competitive entity still beats raw, but the margin is smaller.
- K=32/2000: raw and competitive both mostly close FPM, but competitive still improves CE. This says the entity relation helps the DEQ representation even when FPM is not carrying the win.
- Fixed `residual_relation_entity` at K=32 only slightly beat fixed competitive entity.
- Learned `residual_learned_relation_entity` at K=32 improved again, but only slightly: `avg_loss=4.0878` vs fixed relation `4.0888`, competitive `4.0894`, raw `4.1062`.
- In all K=32 variants FPM stayed effectively closed (`gate_mean ~= 0.003`) and `utility_avg ~= 0`, so the K=32 win should be attributed to pre-DEQ representability, not FPM.
- Validation sweep confirmed the learned relation gain across K/seed:
  - K16 seed0: raw `4.2042`, learned relation `4.1909`.
  - K32 seed13: raw `4.0787`, learned relation `4.0327`.
  - FPM remained neutral or closed in both validations, so this is still a pre-DEQ representation win.
- No-FPM isolation confirmed the effect is independent of FPM:
  - K32 seed13 without FPM: raw `4.0831`, learned relation `4.0439`.
  - Learned relation weights stayed close to the FPM-enabled run, which suggests the representation is not exploiting a memory-specific artifact.

Latest K=32/2000 snapshot:

| mode | avg_loss | utility_avg | gate_mean | interpretation |
| --- | ---: | ---: | ---: | --- |
| raw | 4.1062 | -0.000043 | 0.003412 | no entity context; FPM closed |
| residual_competitive_entity | 4.0894 | -0.000044 | 0.003428 | entity grouping improves CE |
| residual_relation_entity | 4.0888 | -0.000050 | 0.003404 | fixed relation routing is slightly better |
| residual_learned_relation_entity | 4.0878 | -0.000045 | 0.003456 | learned relation routing is best so far, but margin is small |

Validation snapshot:

| case | raw avg_loss | learned relation avg_loss | delta | FPM utility | interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| K16 seed0 | 4.2042 | 4.1909 | -0.0133 | -0.000332 | learned relation improves CE; FPM neutral/slightly negative |
| K32 seed13 | 4.0787 | 4.0327 | -0.0460 | -0.000036 | learned relation strongly improves CE; FPM effectively closed |

No-FPM isolation:

| case | raw avg_loss | learned relation avg_loss | delta | interpretation |
| --- | ---: | ---: | ---: | --- |
| K32 seed13 no-FPM | 4.0831 | 4.0439 | -0.0392 | learned relation improves CE without FPM |

Keep as experimental:

- `residual_competitive_entity`
- `residual_relation_entity`
- `residual_learned_relation_entity`

Do not make any of them default until they pass repeated validation.

Open question:

- Capture the `pre_deq_input` and `pre_deq_entity` lines for `residual_learned_relation_entity` to inspect learned `rel_w=(...)` and entity geometry. Without those lines, the CE improvement is real but the mechanism is not fully characterized.

Latest learned relation geometry:

```text
avg_loss=4.0878
rel_w=(+0.455,+0.272,+0.155,+0.164)
alpha_entity=-0.373817
entropy=0.143999
collapse=0.283484
top1=0.931019
readback_cosine=+0.803007
delta_rms=0.067793
```

Interpretation:

- Learned relation shifted away from raw token identity (`w_x` down from `0.50` to `0.455`).
- It increased previous-token transition (`w_prev` up from `0.25` to `0.272`).
- It kept next-token contrast almost unchanged (`w_next` around `0.15`).
- It increased block context (`w_block` up from `0.10` to `0.164`).
- It improved CE without increasing hard collapse versus fixed relation; `top1` decreased from `0.944928` to `0.931019`.

Status:

- `residual_learned_relation_entity` is **experimental validated** across the first K/seed checks.
- It should not become default yet.
- The CE win survives with FPM disabled, so the mechanism is now classified as a pre-DEQ representation improvement.
- Next step is to use this representation as the base surface when returning to FPM routing/value quality.

## Metrics to read

Primary:

- `summary avg_loss`: main objective.
- `pre_deq_input train_loss`: CE observed by the finite-difference pre-DEQ context learner.

Entity geometry:

- `entropy`: lower means harder grouping; too low can mean collapse.
- `top1`: assignment confidence; high means one entity dominates per token.
- `collapse`: load imbalance among entities.
- `readback_cosine`: how close entity readback is to the original token vector.
- `delta_rms`: size of the entity residual before/after bounding.
- `rel_w=(w_x,w_prev,w_next,w_block)`: learned relation feature weights.

FPM separation:

- `utility_avg` / `ce_gain_no_fpm`: whether FPM is helping CE.
- `gate_mean_avg`: whether FPM is actually open.
- `interference_avg`: prototype/operator interference.

## FPM Handoff Finding

The first handoff diagnostic on K32 seed13 with learned relation showed:

```text
write_read_condition=+0.997206
write_condition=0.176778
read_condition=0.921832
target=0.092176
read_condition_to_target=10.000741
raw_op_rms=1.296750
op_to_target=7.026966
gate_mean=0.004093
```

Interpretation:

- FPM write and read conditions point in almost the same direction.
- The failure is mostly scale: FPM consolidates operators from normalized write conditions, then applies them to unnormalized read conditions about `5.2x` larger.
- This is a structural mismatch between consolidation and retrieval, not a routing-quality issue.
- `AIDEEN_BLOCK_DEQ_FPM_COND=normalized_token_state` is the next experimental test. It keeps the read condition direction but normalizes its row scale to match the write-condition contract.
- A first `normalized_token_state` run fixed read/write scale but also shrank the UAD target because target scaling used the same read condition. This improved retrieval loss numerically but worsened CE (`4.0327 -> 4.0406`).
- The next experiment must decouple operator input scale from target scale:
  - `AIDEEN_BLOCK_DEQ_FPM_COND=normalized_token_state`
  - `AIDEEN_BLOCK_DEQ_FPM_TARGET_SCALE=token_state`
  - Expected: read condition stays normalized while target RMS returns near the historical `0.09` scale.
- That decoupled run restored the target scale and greatly improved operator geometry:
  - `read_condition_to_target`: `10.000741 -> 1.921703`
  - `op_to_target_rms`: `7.026966 -> 1.345831`
  - `norm_mse`: `49.690540 -> 2.834408`
- CE still regressed (`4.0327 -> 4.0373`) and FPM remained effectively closed (`gate_mean≈0.0045`), so the current open question is whether calibrated FPM is directionally bad or simply not allowed to contribute.
- `AIDEEN_BLOCK_DEQ_FPM_GATE_FLOOR` is a temporary, default-off diagnostic for this question. Use it only with an explicit value such as `0.05`; remove or leave disabled after deciding whether a nonzero FPM path improves CE.

Anti-patch check:

- This does not clamp FPM output or lower the gate to hide the symptom.
- It restores the invariant that the operator sees the same input scale at retrieval that it saw during consolidation.
- The target-scale override restores the separate invariant that `utility_aligned_delta` keeps the transition magnitude previously validated as useful.
- The gate floor is not a proposed default fix. It is an intervention probe to separate signal quality from gate closure.
- The `query_token_blend` runs show a monotonic opening curve up to about `gate_mean≈0.40`:
  - no floor: `avg_loss=4.0187`, `utility_avg=+0.000053`, `gate_mean=0.003859`
  - floor `0.20`: `avg_loss=4.0046`, `utility_avg=+0.007662`, `gate_mean=0.201990`
  - floor `0.40`: `avg_loss=3.9722`, `utility_avg=+0.025001`, `gate_mean=0.400663`
  - floor `0.60`: `avg_loss=4.0105`, `utility_avg=+0.016977`, `gate_mean=0.599851`
- This identifies gate calibration as the active bottleneck. FPM is useful in this regime, but the learned gate closes it far below the useful operating range.
- `AIDEEN_BLOCK_DEQ_FPM_GATE_PRIOR` is the next default-off calibration probe. Unlike a hard floor, it mixes the learned gate with an opening prior: `gate = prior + (1-prior) * learned_gate`, so learned selectivity can still open further while the path is not starved at initialization.
- The first prior probe improved over no calibration but underperformed the hard floor at comparable gate means. That suggests uniform prior mixing changes the gate distribution in a less useful way than the intervention floor.
- `AIDEEN_BLOCK_DEQ_FPM_GATE_LOGIT_OFFSET` is the next default-off probe. It preserves relative gate selectivity and shifts only the logit calibration: `gate = sigmoid(logit + offset)`. This directly tests whether the failure is a bias/calibration error in the FPM gate logits.
- The first logit-offset probe was worse than both floor and baseline despite reaching comparable gate means:
  - offset `4.5`: `avg_loss=4.0430`, `utility_avg=-0.000449`, `gate_mean=0.018149`
  - offset `5.0`: `avg_loss=4.0624`, `utility_avg=-0.001911`, `gate_mean=0.256238`
  - offset `5.5`: `avg_loss=4.0640`, `utility_avg=-0.003094`, `gate_mean=0.321522`
- Classification:
  - `FPM_GATE_FLOOR`: experimental useful. It exposes a real bandwidth requirement and produces the current best result at `0.40`, but remains a diagnostic/intervention, not a default policy.
  - `FPM_GATE_PRIOR`: rejected as a replacement for floor in this profile. It opens FPM but underperforms at comparable gate means.
  - `FPM_GATE_LOGIT_OFFSET`: rejected as a replacement for floor in this profile. It confirms the issue is not just a scalar logit bias.
- The floor implementation is constrained by `fpm_cap`, so it cannot override path-level capacity limits in slot profiles.
- `AIDEEN_BLOCK_DEQ_FPM_GATE_MIN_BANDWIDTH` is the structural form of the useful floor. It is default-off and means "guarantee at least this fraction of the allowed FPM capacity": `min_gate = bandwidth * fpm_cap`.
- In block mode, `FPM_GATE_MIN_BANDWIDTH=0.40` should reproduce `FPM_GATE_FLOOR=0.40`. In slot mode, it scales with the slot FPM cap instead of forcing an absolute gate.
- Long K32 8000-step validation confirms `FPM_GATE_MIN_BANDWIDTH=0.40` against no-bandwidth controls:
  - seed `0`: `avg_loss 2.0170 -> 1.9884`, `utility_avg +0.000028 -> +0.028525`, `gate_mean 0.001442 -> 0.400140`
  - seed `13`: `avg_loss 1.9445 -> 1.8963`, `utility_avg +0.000040 -> +0.046280`, `gate_mean 0.001933 -> 0.400140`
  - seed `42`: `avg_loss 2.0571 -> 2.0470`, `utility_avg +0.000066 -> +0.004465`, `gate_mean 0.001903 -> 0.400159`
- Classification update: `FPM_GATE_MIN_BANDWIDTH=0.40` is an experimental stable baseline for the `query_token_blend + utility_aligned_delta + token_state target scale` profile. It is not promoted to global default until slot-mode and non-synthetic/longer-profile validation pass.
- Remaining concern: `alpha_entity≈-0.47` in long runs is close to the `-0.50` clamp, suggesting the pre-DEQ entity context may still be capacity-limited.

### Slot-mode validation

Target failure mode:
The block-mode result could have been an artifact of operating directly on token/block states. Slot mode changes the DEQ geometry by routing tokens into a smaller slot field before solving and cross-reading back to tokens, so FPM bandwidth must be validated there separately.

Structural rationale:
`AIDEEN_BLOCK_DEQ_MODE=slots` moves the solve from token/block states to routed slot states. `FPM_GATE_MIN_BANDWIDTH=0.40` is defined relative to the path cap, so in slot mode it should open only a capped fraction of FPM bandwidth rather than forcing an absolute block-mode gate. The observed gate around `0.08` is consistent with `0.40 * slot_cap`.

Bandwidth validation, K32 slots4 2000-step:

| seed | no bandwidth avg_loss | bandwidth400 avg_loss | delta | gate_mean bandwidth | interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 3.6286 | 3.3401 | -0.2885 | 0.080040 | bandwidth improves CE |
| 13 | 3.6256 | 3.3559 | -0.2697 | 0.080011 | bandwidth improves CE |
| 42 | 3.6227 | 3.4237 | -0.1990 | 0.080039 | bandwidth improves CE |

Entity ablation with slot mode and bandwidth400:

| seed | raw avg_loss | learned relation avg_loss | delta | interpretation |
| --- | ---: | ---: | ---: | --- |
| 0 | 3.5234 | 3.3401 | -0.1833 | learned relation still helps |
| 13 | 3.5095 | 3.3559 | -0.1536 | learned relation still helps |
| 42 | 3.5895 | 3.4237 | -0.1658 | learned relation still helps |

Classification:

- `FPM_GATE_MIN_BANDWIDTH=0.40` generalizes from block mode to slot mode in this synthetic probe.
- `residual_learned_relation_entity` is not replaced by slots; it remains complementary and improves the representation entering the slot solve.
- Current best synthetic profile is `slots + residual_learned_relation_entity + query_token_blend + token_state target scale + bandwidth400`.

Utility metric note:

- `fpm_utility` is a per-step CE ablation difference: `loss_without_fpm - loss_pre`.
- `memory_utility` is also a per-step ablation difference: `loss_without_memory - loss_pre`.
- `fpm_replay_utility` currently duplicates the same expression as `fpm_utility` in `block_deq_probe`.
- These values are expected to be noisy because they compare separate forward passes while training state, memory contents, routing, and token windows move each step.
- Slot validation showed this clearly: CE improved 3/3 seeds even when average `utility_avg` was near zero or negative for one seed. Therefore utility metrics are diagnostics, not the final objective.
- `block_deq_probe` now prints aggregate volatility diagnostics (`std`, min/max, positive-rate) so noisy utility traces are interpreted by distribution shape rather than average alone.

### Pre-DEQ alpha capacity probe

Target failure mode:
Long K32 bandwidth runs pushed `alpha_entity` close to the fixed `-0.50` clamp. The hypothesis was that pre-DEQ entity context still wanted more residual authority and that the clamp might be limiting the learned relation pathway.

Structural rationale:
The tested dynamic change relaxed the finite-difference learner's `alpha_entity` clamp from `0.50` to `0.75` and `1.00`. If the clamp were the active bottleneck, the wider range should improve CE and/or FPM utility while moving `alpha_entity` beyond the old bound.

Validation:

| K32 seed13 bandwidth400 2000-step alpha max | avg_loss | utility_avg | alpha_entity | interpretation |
| --- | ---: | ---: | ---: | --- |
| 0.50 | 3.9722 | +0.025001 | -0.384854 | best of probe |
| 0.75 | 3.9726 | +0.024019 | -0.474660 | slightly worse; still inside old bound |
| 1.00 | 3.9726 | +0.024019 | -0.474660 | identical to 0.75 |

Anti-patch conclusion:
The alpha clamp is not the current 2000-step bottleneck. Relaxing it neither improves CE nor FPM utility, and the learned value does not need the additional range. The `AIDEEN_BLOCK_DEQ_PRE_DEQ_ALPHA_MAX` probe was therefore rejected and removed rather than left as a dead tuning knob.

### Non-synthetic corpus-token probe

Target failure mode:
The previous slot/FPM validation used synthetic token streams. That left open the possibility that the bandwidth win was an artifact of the generator rather than a property of the memory handoff.

Structural rationale:
`block_deq_probe` now accepts `AIDEEN_BLOCK_DEQ_TOKEN_FILE`. The file is read as real corpus bytes, filtered for printable text plus newline/tab, and deterministically projected into the probe vocab. `AIDEEN_BLOCK_DEQ_TOKEN_SEED` becomes a corpus offset. This keeps the same model, memory equations, FPM handoff, and diagnostics while changing only the token distribution.

Anti-patch check:
This is a measurement/data-source change, not a compensating dynamic. It does not alter gate equations, memory equations, learning rates, or default synthetic behavior. It restores the required validation invariant: compare synthetic and non-synthetic behavior inside the same probe surface before moving conclusions to the full trainer.

Operational diagnostic fix:
Long non-synthetic runs were initially too slow to inspect because the probe printed every step. `AIDEEN_BLOCK_DEQ_LOG_EVERY` now controls per-step logging. Default `1` preserves existing behavior; `0` suppresses per-step logs while keeping all aggregate diagnostics active. The first version accidentally skipped aggregate learned-gate summaries when logging was disabled; that was corrected so `LOG_EVERY=0` only suppresses per-step text.

Validation setup:

- Corpus: `aideen-bench/tinyshakespeare.txt`
- Mode: `slots`
- Slots: `4`
- K: `32`
- Steps: `2000`
- Seeds/offsets: `0`, `13`, `42`
- Shared profile: `residual_learned_relation_entity + query_token_blend + token_state target scale + conditional trainable FPM gate`
- Compared `FPM_GATE_MIN_BANDWIDTH=0.0` versus `0.40`

Results:

| seed | no bandwidth loss | bandwidth400 loss | loss delta | no bandwidth gate | bandwidth gate | no bandwidth utility | bandwidth utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.8644 | 1.7750 | -0.0894 | 0.013838 | 0.089381 | +0.000009 | -0.001026 |
| 13 | 1.8618 | 1.7835 | -0.0783 | 0.009890 | 0.087398 | -0.000201 | -0.001876 |
| 42 | 1.8659 | 1.7829 | -0.0830 | 0.014914 | 0.089086 | +0.000035 | -0.000752 |

Interpretation:

- Bandwidth improves non-synthetic corpus-token CE in all three seeds.
- Average loss improves from `1.8640` to `1.7805` (`-0.0836`), while `ppl_proxy` moves from about `6.45` to about `5.93`.
- The same mechanism from synthetic validation appears again: no-bandwidth leaves FPM nearly closed (`gate_mean ~= 0.010-0.015`), bandwidth keeps a real signal path (`gate_mean ~= 0.087-0.089`).
- The per-step `fpm_utility` average is still near zero or negative under bandwidth. That is not a contradiction: the immediate ablation utility is noisy and local, while the trained trajectory with a live FPM path reaches a lower CE. Primary objective wins; utility is a diagnostic distribution, not the selection criterion.
- `retrieval_loss_avg` improves materially with bandwidth on corpus tokens (`~0.136-0.144` down to `~0.087-0.092`), which is a mechanistic gain even when instantaneous utility is noisy.
- Current blocker is not “FPM cannot help real text”; the blocker is that our per-step utility/reward signal is a weak proxy for the longer-horizon CE benefit.

Classification:

- `AIDEEN_BLOCK_DEQ_TOKEN_FILE`: default-stable measurement feature.
- `AIDEEN_BLOCK_DEQ_LOG_EVERY`: default-stable diagnostic feature.
- `FPM_GATE_MIN_BANDWIDTH=0.40`: validated useful on synthetic slots and corpus-token probe, but still experimental as a default until full trainer validation.
- Next causal target: improve utility/reward alignment so the gate learns the longer-horizon FPM benefit instead of treating many useful bandwidth runs as locally negative.

### Learned gate reward and fusion-bias invariant

Target failure mode:
No-bandwidth FPM remained almost closed even after the `retrieval_advantage`
reward learned positive gate weights. The actor was asking for more FPM
bandwidth, but the effective fusion gate stayed near zero.

Observed before the fix:

| seed | learned cap | desired FPM gate | actual gate | actual / desired | fpm_bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.193623 | 0.151001 | 0.002538 | 0.016806 | -3.808584 |
| 13 | 0.186533 | 0.146231 | 0.017303 | 0.118327 | -3.810056 |
| 42 | 0.183523 | 0.152798 | 0.018000 | 0.117804 | -3.814707 |

Structural rationale:
The actor/cap path was not the active bottleneck. The fusion target requested a
nonzero FPM gate (`desired_fpm ~= 0.15`), but `MemoryFusion` updated the scalar
gate bias with:

```text
bias_grad += desired_gate - 0.5
```

That is the wrong invariant. In slot mode a correct desired gate can be well
below `0.5`; for example `desired_fpm=0.15`. Comparing that target to `0.5`
pushes the bias downward even when the current gate is `0.01` and should open.
The update must compare target gate to current gate:

```text
bias_grad += desired_gate - current_gate
```

Anti-patch check:
This is not a floor, prior, gain increase, or logit offset. It does not force
FPM open. It fixes the local control equation where the error originates:
the scalar gate bias now moves according to tracking error against the current
gate, not according to an unrelated global midpoint. If the gate is above the
target it closes; if it is below the target it opens.

Measurement added:

- `gate_control`: compares base cap, learned cap, desired FPM gate, actual gate,
  `actual_to_cap`, and `actual_to_desired`.
- `gate_actor`: prints heuristic multiplier, learned delta, final multiplier,
  fusion FPM bias, and policy reward.
- `ctx_corr_retrieval_adv` / `ctx_corr_fpm_utility`: measures whether available
  context features predict reward. This is diagnostic only.

Validation after the fix, corpus-token slots4 K32 2000-step:

| seed | avg_loss | gate_mean | desired_fpm | actual / desired | retrieval_loss | utility_avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.6906 | 0.174100 | 0.148371 | 1.173404 | 0.055833 | -0.002146 |
| 13 | 1.6874 | 0.174120 | 0.154489 | 1.127066 | 0.057184 | -0.002276 |
| 42 | 1.7064 | 0.174689 | 0.153279 | 1.139676 | 0.059292 | -0.001548 |

Comparison to prior corpus-token baselines:

| profile | avg loss across seeds | gate mean | interpretation |
| --- | ---: | ---: | --- |
| no bandwidth, old bias | ~1.8640 | ~0.010-0.015 | FPM starved |
| bandwidth400 intervention | ~1.7805 | ~0.087-0.089 | FPM helps if forced open |
| bias invariant fix + retrieval advantage | ~1.6948 | ~0.174 | FPM opens through learned dynamics and beats fixed bandwidth |

Interpretation:

- The active failure was fusion gate bias calibration, not lack of FPM signal.
- `retrieval_advantage` plus the bias invariant fix lets the model open FPM
  without fixed bandwidth and improves CE beyond the bandwidth diagnostic.
- `fpm_utility` remains negative on average despite the large CE win. This
  further confirms that immediate local ablation utility is not a reliable
  primary reward for FPM gate learning.
- The fixed system slightly overtracks the desired FPM gate (`actual_to_desired
  ~= 1.13-1.17`). This is acceptable for the current validation but should be
  monitored in longer/full-trainer runs.

Long validation after the fix, corpus-token slots4 K32 8000-step:

| seed | avg_loss | ppl_proxy | gate_mean | desired_fpm | actual / desired | retrieval_loss | utility_avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.6531 | 1.9214 | 0.174282 | 0.125859 | 1.384745 | 0.038208 | -0.002122 |
| 13 | 0.6582 | 1.9313 | 0.174628 | 0.128255 | 1.361572 | 0.039307 | -0.002444 |
| 42 | 0.6610 | 1.9366 | 0.176525 | 0.140189 | 1.259196 | 0.039965 | -0.001262 |

The long run strengthens the conclusion: FPM remains open without fixed
bandwidth, retrieval loss improves further, and CE keeps improving with more
steps. The average local `fpm_utility` is still negative, so it should not be
used as the primary reward. It measures same-step ablation utility
(`loss_without_fpm - loss_pre`), not cumulative training benefit from a live FPM
path. In this profile FPM improves the learned trajectory while sometimes
hurting or failing to help an isolated same-step ablation.

Classification:

- Fusion bias tracking (`desired - current`): default-stable structural fix,
  pending broader regression validation because it affects all fusion gate
  training paths.
- `retrieval_advantage`: experimental useful reward mode. It is not default.
- Disabling high-similarity closure only under `retrieval_advantage`:
  experimental useful for this reward mode.
- Gate control/context correlation diagnostics: temporary diagnostics. Keep
  until full trainer validation decides whether the actor should become a
  normal forward-time policy.

## Suggested next run

The probe supports `AIDEEN_BLOCK_DEQ_TOKEN_SEED` as a deterministic offset for synthetic token generation. Default is `0`, so existing runs are unchanged.

Run the validation script:

```bash
bash phase7_pre_deq_validation.sh
```

Then summarize:

```bash
for f in logs/contextual_memory_validation/*.log; do
  echo ""
  echo "===== $(basename "$f") ====="
  grep -E "^(summary|--- FPM Pipeline|--- FPM Signal Flow|--- FPM Utility Alignment|--- Pre-DEQ Input Context|  pipeline_|  signal_|  utility_alignment|  pre_deq_input|  pre_deq_entity|delta_when_|delta_good_minus_bad)" "$f"
done
```

Single learned relation run, if needed:

```bash
AIDEEN_BLOCK_DEQ_K=32 \
AIDEEN_BLOCK_DEQ_STEPS=2000 \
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
AIDEEN_BLOCK_DEQ_PRE_DEQ_INPUT_CONTEXT=residual_learned_relation_entity \
AIDEEN_BLOCK_DEQ_TRAIN_PRE_DEQ_CONTEXT=true \
AIDEEN_BLOCK_DEQ_PRE_DEQ_CONTEXT_LR=0.05 \
AIDEEN_BLOCK_DEQ_TRAIN_DECODER=true \
cargo run -p aideen-training --bin block_deq_probe \
| tee logs/contextual_memory/uad_linear_learned_relation_entity_k32_2000.log
```
