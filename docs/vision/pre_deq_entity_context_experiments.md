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
