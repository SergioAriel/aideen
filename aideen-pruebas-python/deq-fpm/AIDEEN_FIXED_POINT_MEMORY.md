# AIDEEN Fixed Point Memory: Technical Model Card

## Abstract

AIDEEN is an experimental byte-level language model built around a residual-coordinate Deep Equilibrium Model (DEQ). Instead of stacking many explicit layers, AIDEEN computes a proposal representation and then solves for a correction through a fixed-point operator. The current Fixed Point Memory (FPM) experiment extends that operator so memory is no longer an external post-DEQ cache or readout. Memory becomes part of the equilibrium computation itself.

The present implementation is not the final architecture. It is a validated research checkpoint that clarifies the intended meaning of Fixed Point Memory:

> Fixed Point Memory is a recurrent selective memory whose read/write trajectory participates in the fixed-point function, and whose persistent state is exported from the converged equilibrium.

This document explains the current system, how the memory works, why it is called Fixed Point Memory, and what must still be validated.

---

## 1. Motivation

AIDEEN is built around the idea that a language model can be organized as a
fixed-point computation rather than as a stack of explicit transformer blocks.
The model first constructs a proposal representation, then solves for a
correction that should make the final representation both predictive and stable
under repeated application of the same operator.

The memory mechanism must satisfy a stricter contract than a conventional
post-processing cache:

- it must influence the representation being solved by the DEQ;
- it must remain causal;
- it must be token-differentiated, not a single global bias;
- it must preserve a compact persistent state across blocks;
- it must avoid turning into a second unrelated readout path after the DEQ.

The central design principle is:

```text
Weak direction:
    DEQ -> z* -> memory/readout only modifies prediction afterward

FPM direction:
    memory participates in f_theta -> DEQ solves with memory -> z* is formed with memory
```

This is why the current experiment moved memory into the fixed-point function rather than keeping it as an external backend.

---

## 2. Current AIDEEN Baseline Without Memory

The clean baseline lives in:

```text
/Users/sergiosolis/Programacion/AIDEEN-deq-only/aideen-pruebas-python/deq-fpm/aideen.py
```

Its architecture contract is:

```text
embed -> proposal P(x) -> fixed causal KV context C(P,x) ->
DEQ over correction u where z = P(x) + u -> lm_head
```

### 2.1 Proposal

The proposal network produces a first predictive representation:

```text
P = Proposal(x)
```

It uses local causal convolution, point projection, MLP, and RMSNorm. It is intended to be a decent initial representation, not the whole model.

### 2.2 Fixed causal context

A causal KV-style read is computed once from proposal/input geometry:

```text
C = CoreKV(P, x)
```

This is not recurrent memory. It is per-block causal context.

### 2.3 Residual-coordinate DEQ

The DEQ solves for a correction `u`:

```text
u* = fixed_point(F_u(u; P, C, x))
z* = P + u*
```

This framing was important because it made the DEQ stable: the solver refines a bounded correction instead of trying to synthesize the entire hidden state from scratch.

---

## 3. Fixed Point Memory Experiment

The FPM experiment lives in:

```text
/Users/sergiosolis/Programacion/AIDEEN-deq-only/aideen-pruebas-python/deq-fpm/aideen-memory-deq.py
```

Its architecture contract is:

```text
embed -> proposal P(x) -> fixed causal KV context C(P,x) ->
DEQ over joint state [u, m_seq]
```

The memory trajectory is computed inside `f_theta` from:

- current correction iterate `u_i`,
- proposal `P`,
- fixed causal context `C`,
- previous persistent memory boundary `M_prev`.

At convergence:

```text
z* = P + u*
M_next = last(m_seq*)
```

---

## 4. Equations

### 4.1 External boundary state

At the beginning of a block, the model receives a persistent memory boundary:

```text
M_prev in R^{B x D}
```

If no previous memory exists, it starts at zero.

This boundary is fixed during the solve. The changing memory trajectory is generated inside the fixed-point operator from the current `u`.

### 4.2 Memory source

For each DEQ iteration, the memory source is:

```text
source_t = RMSNorm(P_t + u_t) + RMSNorm(C_t)
```

This is deliberate. Memory is not written from raw embeddings alone and not from a post-DEQ representation. It is written from the representation currently being refined by the DEQ, plus the fixed causal context.

### 4.3 Selective write and retention

For each token `t`:

```text
key_t   = softplus(W_key source_t)
value_t = tanh(W_value source_t)
decay_t = decay_min + (decay_max - decay_min) * sigmoid(W_decay source_t)
gate_t  = sigmoid(W_gate source_t)
```

The recurrent memory state evolves causally:

```text
m_t = decay_t * m_{t-1} + write_scale * key_t * value_t
```

Then each token reads:

```text
read_t = memory_scale * gate_t * W_out(RMSNorm(m_t))
```

This gives the memory four important mechanisms:

| Component | Role |
|---|---|
| `key_t` | how much / where to write |
| `value_t` | what content to write |
| `decay_t` | how much previous memory to retain |
| `gate_t` | receptance/read permission for current token |

### 4.4 Fixed-point update

The residual-coordinate DEQ update becomes:

```text
h_t = branch_norm(u_branch, p_branch, x_branch, C)
direction_t = normalize(MLP(h_t))
candidate_u_t = lambda * u_t + scale * direction_t + read_t
u_next_t = (1 - beta) * u_t + beta * candidate_u_t
```

The joint DEQ state is:

```text
joint = concat(u, m_seq)
```

The solver applies:

```text
joint_next = concat(u_next, memory_seq_next)
```

---

## 5. Why This Is Fixed Point Memory

The current implementation qualifies as Fixed Point Memory because:

1. Memory is inside `f_theta`.
2. Memory read affects the next DEQ correction `u_next`.
3. The memory trajectory is recomputed from the current DEQ iterate.
4. The exported persistent memory comes from the converged memory trajectory.
5. There is no post-DEQ rescue backend.

The structure is:

```text
M_prev
  -> f_theta(u_i, P, C, M_prev)
      -> memory_scan(u_i, P, C, M_prev)
      -> memory_read_i
      -> u_{i+1}
      -> m_seq_{i+1}
  -> solve until [u*, m_seq*]
  -> z* = P + u*
  -> M_next = last(m_seq*)
```

This is different from a cache. A cache stores external traces. FPM participates in the equilibrium function.

---

## 6. What The Memory Stores

The memory stores a compressed recurrent state:

```text
M in R^{B x D}
```

It does not store all previous tokens. It stores the result of a selective causal recurrence over the current block, initialized from the previous block memory.

Semantically, it stores:

```text
selective historical correction-context derived from P + u and C
```

More concretely, it stores a filtered mixture of per-token write vectors:

```text
M_next ~= selective_sum_t(decay, key_t * value_t)
```

Because `source_t` includes `P + u_t`, the memory is tied to the current representation geometry, not an unrelated external feature space.

---

## 7. Is It Long-Term Memory?

Yes, but compressed.

The persistent state carries across blocks:

```text
block 1: M_0 -> M_1
block 2: M_1 -> M_2
block 3: M_2 -> M_3
...
```

So it can preserve information indefinitely in principle. But it is not a full KV-cache over all past tokens. It is O(1) per stream:

```text
memory cost = B x D
```

This means it trades exact recall for recurrent compression.

---

## 8. Relationship To RWKV And Mamba

The memory borrows concepts from recurrent selective sequence models:

| Idea | RWKV/Mamba-like? | Current FPM |
|---|---:|---|
| recurrent state | yes | yes |
| input-dependent retention | yes | yes, via `decay_t` |
| write content | yes | yes, via `value_t` |
| write strength/key | yes | yes, via `key_t` |
| receptance/read gate | yes | yes, via `gate_t` |
| scan over sequence | yes | yes, currently Python loop |
| fixed-point solve | no | yes |

The main difference:

```text
RWKV/Mamba advance state once per token.
AIDEEN-FPM solves a fixed point where memory read participates in the equilibrium.
```

---

## 9. Relationship To DEQ Literature

The closest literature anchor is the original Deep Equilibrium Model idea: a sequence model is represented as the fixed point of a single repeated nonlinear block.

AIDEEN-FPM follows that spirit by putting the memory read inside the repeated block rather than after it.

However, the exact AIDEEN-FPM mechanism is not a standard published module with this name. It is a research design that combines:

- residual-coordinate DEQ;
- causal recurrent selective memory;
- fixed-point solving over correction plus memory trajectory.

The important conceptual alignment is:

```text
memory is part of the implicit layer, not an external post-processing step.
```

---

## 10. Important Implementation Detail: Controlled Joint State

The current joint state is:

```text
joint = [u, m_seq]
```

But the implementation intentionally recomputes `m_seq` from `u` and `M_prev` instead of using the previous `m_seq` input as a free independent variable.

In code shape:

```python
u, _memory_seq = joint.chunk(2, dim=-1)
u_next, memory_seq_next = core(u, proposal, x, context, memory_boundary)
return cat([u_next, memory_seq_next])
```

This means the mathematical structure is closer to:

```text
u* = F_u(u*, G(u*, P, C, M_prev), P, C)
m* = G(u*, P, C, M_prev)
```

rather than a fully unconstrained coupled system:

```text
u*, m* = F(u*, m*, P, C, M_prev)
```

This is intentional for now. It reduces the risk that memory becomes a second unstable hidden solver while still allowing memory to participate in the equilibrium.

---

## 11. Validation Snapshot

Corpus:

```text
corpora/corpus_fineweb_edu_50mb.txt
```

Configuration:

```text
steps=8000
batch_size=8
seq_len=128
d_model=128
deq_iters=8
seed=0
```

Comparison:

| run | eval_stateful | eval_random | deq_residual | target_prob | TPS |
|---|---:|---:|---:|---:|---:|
| no_memory | 1.6077 | 1.6407 | 0.003196 | 0.41595 | 4664 |
| u_cache | 1.6018 | 1.6427 | 0.003085 | 0.41295 | 4476 |
| selective_u_kv | 1.6082 | 1.6722 | 0.003234 | 0.41684 | 4315 |
| memory_deq_joint | 1.5878 | 1.5983 | 0.001980 | 0.42444 | 2658 |

Internal memory signals at 8000:

```text
memory_read_rms        = 0.056167
memory_token_delta_rms = 0.028868
memory_gate_mean       = 0.4818
memory_decay_mean      = 0.4640
memory_write_scale     = 0.0235
deq_u_residual         = 0.002800
deq_memory_residual    = 0.000037
```

Interpretation:

- the memory is not dead;
- token-wise memory read is not uniform;
- the memory component converges tightly;
- the full DEQ residual improves over no-memory;
- quality improves, but throughput drops.

---

## 12. Design Properties

The implementation is intentionally minimal enough to make the memory contract
auditable. The important ownership boundaries are:

```text
persistent owner: MemoryState.state [B,D]
token-local history: memory_seq [B,T,D]
fixed-point variable: [u, memory_seq]
```

---

## 13. Structural Invariants

### 13.1 Memory participates before prediction

The memory read is part of the fixed-point operator. It is not a post-DEQ
backend applied only after `z*` already exists.

### 13.2 Token-specific memory read

`memory_token_delta_rms` is nonzero, which means the memory read varies token by token.

### 13.3 Writer receives gradients from the main objective

Because memory read is inside `f_theta`, memory parameters affect the current loss directly. They do not depend only on a probe loss for future-block supervision.

### 13.4 Memory geometry matches the DEQ state

Memory writes from:

```text
RMSNorm(P + u) + RMSNorm(C)
```

That places memory in the same representational geometry as the DEQ correction.

### 13.5 Prediction and residual are measured together

The key validation target is not only lower language-model loss. The memory
should improve prediction while preserving or improving fixed-point stability.
In the current seed 0 run, both eval loss and DEQ residual improved.

---

## 14. Current Weaknesses

### 14.1 Cost

Throughput drops from roughly `4664 TPS` to `2658 TPS` in the 8000-step seed 0 comparison.

This is expected because memory scan is recomputed inside each DEQ function evaluation. Future Rust/WGSL work should move this toward an efficient scan kernel.

### 14.2 Only one confirmed seed at 8000

Seed 0 is strong. Seed 1 is required before treating this as stable.

### 14.3 Memory state is compressed

The memory is O(1), not exact recall. It may need additional mechanisms later for long-document factual recall.

### 14.4 Controlled joint solve, not fully free joint memory

The current design solves `[u, m_seq]`, but `m_seq` is a deterministic trajectory from `u`, not an independently evolving solver variable. This is likely good for stability, but it should be named honestly.

### 14.5 Python loop scan

The current implementation uses a Python loop over sequence length. It is correct for validation, but not final for performance.

---

## 15. Acceptance Criteria Before Promotion

Do not move this into `aideen.py` default until:

1. Seed 1 confirms the seed 0 trend.
2. At least one longer run confirms no late degradation.
3. Memory read remains nonzero and token-differentiated.
4. `deq_memory_residual` remains small.
5. `deq_residual` remains lower than no-memory.
6. Eval loss improves enough to justify the throughput hit.
7. The code path is cleaned and named as FPM, with experimental variants kept outside the default model.

---

## 16. Suggested Next Experiments

### Experiment 1: seed validation

Run `aideen-memory-deq.py` at 8000 steps with seed 1.

Expected pass condition:

```text
eval_stateful <= no_memory_seed1
residual < no_memory_seed1
memory_read_rms nonzero
memory_token_delta_rms nonzero
```

### Experiment 2: memory scale calibration

Only after seed validation:

```text
memory_scale: 0.04, 0.08, 0.12
```

Goal: find whether the current memory read is underpowered or near optimal.

### Experiment 3: write-scale behavior

Check whether `memory_write_scale` drifting down is healthy selectivity or underwriting.

### Experiment 4: parallel scan design

Port the causal memory scan to a Rust/WGSL associative scan once the math is stable.

---

## 17. Naming

Recommended names:

- architecture: `AIDEEN-FPM`
- mechanism: `Fixed Point Memory`
- implementation label: `memory_deq_joint`
- precise mathematical label: `controlled joint fixed-point memory over [u, m_seq]`

Avoid these names:

- `rwkv_memory`, because it is not RWKV;
- `mamba_memory`, because it is not Mamba;
- `post_deq_memory`, because the mechanism is not applied only after the DEQ solve;
- `cache`, because the mechanism is not primarily cache retrieval.

---

## 18. Bottom Line

This implementation matches the core FPM intuition closely enough to deserve the name.

It is not finished. It is expensive and still needs seed validation. But the architecture now follows the intended contract:

```text
memory is no longer outside the fixed point trying to help afterward;
memory is now part of the fixed-point computation itself.
```

That is the architectural jump.
