# AIDEEN Fixed Point Memory: Technical Model Card

## Abstract

AIDEEN is an experimental byte-level language model built around a residual-coordinate Deep Equilibrium Model (DEQ). Instead of stacking many explicit layers, AIDEEN computes a proposal representation and solves for a correction through a fixed-point operator. Fixed Point Memory (FPM) extends that operator so memory is not an external post-DEQ rescue path: the recurrent memory trajectory participates in the fixed-point computation itself.

Current checkpoint:

```text
embed -> proposal P(x) -> fixed causal KV context C(P,x) -> DEQ over joint state [u, m_seq]
z* = P + u*
M_next = last(m_seq*)
```

This document describes the current validated checkpoint, not a final production architecture.

---

## 1. Motivation

AIDEEN is organized around a fixed-point computation rather than a stack of explicit transformer blocks. The model first constructs a proposal representation, then solves for a correction that should make the final representation both predictive and stable under repeated application of the same operator.

The memory mechanism must satisfy a stricter contract than a conventional post-processing cache:

- it must influence the representation being solved by the DEQ;
- it must remain causal;
- it must be token-differentiated, not a single global bias;
- it must preserve compact persistent state across blocks;
- it must avoid becoming a second unrelated readout path after the DEQ.

Core principle:

```text
Weak direction:
    DEQ -> z* -> memory/readout only modifies prediction afterward

FPM direction:
    memory participates in f_theta -> DEQ solves with memory -> z* is formed with memory
```

---

## 2. Clean No-Memory Baseline

The clean no-memory baseline lives in:

```text
/Users/sergiosolis/Programacion/AIDEEN-deq-only/aideen-pruebas-python/deq-fpm/aideen.py
```

Architecture contract:

```text
embed -> proposal P(x) -> fixed causal KV context C(P,x) ->
DEQ over correction u where z = P(x) + u -> lm_head
```

### Proposal

```text
P = Proposal(x)
```

The proposal network creates the first predictive representation. It is intentionally not the whole model.

### Fixed causal context

```text
C = CoreKV(P, x)
```

This is per-block causal context. It is not recurrent memory.

### Residual-coordinate DEQ

```text
u* = fixed_point(F_u(u; P, C, x))
z* = P + u*
```

This framing stabilizes the DEQ because the solver refines a bounded correction instead of synthesizing the entire hidden state from scratch.

---

## 3. FPM Implementation

The FPM checkpoint lives in:

```text
/Users/sergiosolis/Programacion/AIDEEN-deq-only/aideen-pruebas-python/deq-fpm/aideen-memory-deq.py
```

Architecture contract:

```text
embed -> proposal P(x) -> fixed causal KV context C(P,x) ->
DEQ over joint state [u, m_seq]
```

The memory trajectory is computed inside `f_theta` from:

- current correction iterate `u_i`;
- proposal `P`;
- fixed causal context `C`;
- previous persistent memory boundary `M_prev`.

At convergence:

```text
z* = P + u*
M_next = last(m_seq*)
```

---

## 4. Equations

### External Boundary State

At the beginning of a block, the model receives:

```text
M_prev in R^{B x D}
```

If no previous memory exists, it starts at zero. This boundary is fixed during the solve. The per-token memory trajectory is regenerated inside the fixed-point operator from the current `u`.

### Memory Source

For each DEQ iteration:

```text
source_t = RMSNorm(P_t + u_t) + RMSNorm(C_t)
```

Memory is written from the representation currently being refined by the DEQ plus fixed causal context. It is not written from a post-DEQ backend.

### Selective Write And Retention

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

Each token reads:

```text
read_t = memory_scale * gate_t * W_out(RMSNorm(m_t))
```

### Fixed-Point Update

```text
h_t = branch_norm(u_branch, p_branch, x_branch, C)
direction_t = normalize(MLP(h_t))
candidate_u_t = lambda * u_t + scale * direction_t + read_t
u_next_t = (1 - beta) * u_t + beta * candidate_u_t
```

The joint DEQ state is:

```text
joint = concat(u, m_seq)
joint_next = concat(u_next, memory_seq_next)
```

---

## 5. Why This Is Fixed Point Memory

FPM is not a cache bolted after prediction. It qualifies as fixed-point memory because:

1. memory is inside `f_theta`;
2. memory read affects the next DEQ correction `u_next`;
3. the memory trajectory is recomputed from the current DEQ iterate;
4. persistent memory is exported from the converged memory trajectory;
5. there is no post-DEQ rescue backend.

Flow:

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

---

## 6. What The Memory Stores

The persistent memory is compressed:

```text
M in R^{B x D}
```

It does not store all previous tokens. It stores a selective causal recurrence over the current block, initialized from the previous block boundary:

```text
M_next ~= selective_sum_t(decay, key_t * value_t)
```

Semantically:

```text
selective historical correction-context derived from P + u and C
```

Because `source_t` includes `P + u_t`, the memory is tied to AIDEEN's current representation geometry.

---

## 7. Is It Long-Term Memory?

Yes, but compressed.

```text
block 1: M_0 -> M_1
block 2: M_1 -> M_2
block 3: M_2 -> M_3
...
```

The state can persist indefinitely in principle, but it is not exact recall. It is O(1) per stream:

```text
memory cost = B x D
```

This trades exact retrieval for recurrent compression.

---

## 8. Relationship To RWKV And Mamba

| Idea | RWKV/Mamba-like? | Current FPM |
|---|---:|---|
| recurrent state | yes | yes |
| input-dependent retention | yes | yes, via `decay_t` |
| write content | yes | yes, via `value_t` |
| write strength/key | yes | yes, via `key_t` |
| receptance/read gate | yes | yes, via `gate_t` |
| scan over sequence | yes | yes, currently Python loop |
| fixed-point solve | no | yes |

Main difference:

```text
RWKV/Mamba advance state once per token.
AIDEEN-FPM solves a fixed point where memory read participates in the equilibrium.
```

---

## 9. Relationship To DEQ Literature

The closest anchor is the original DEQ idea: a sequence model can be represented as the fixed point of a repeated nonlinear block. AIDEEN-FPM follows that spirit by placing memory inside the implicit layer rather than after it.

The exact mechanism is not a standard published module under this name. It combines:

- residual-coordinate DEQ;
- causal recurrent selective memory;
- fixed-point solving over correction plus memory trajectory.

Important alignment:

```text
memory is part of the implicit layer, not an external post-processing step.
```

---

## 10. Controlled Joint State

The current joint state is:

```text
joint = [u, m_seq]
```

But `m_seq` is intentionally regenerated from `u` and `M_prev`, instead of treated as a free independent solver variable:

```python
u, _memory_seq = joint.chunk(2, dim=-1)
u_next, memory_seq_next = core(u, proposal, x, context, memory_boundary)
return cat([u_next, memory_seq_next])
```

Mathematically this is closer to:

```text
u* = F_u(u*, G(u*, P, C, M_prev), P, C)
m* = G(u*, P, C, M_prev)
```

rather than:

```text
u*, m* = F(u*, m*, P, C, M_prev)
```

This is a stability choice, not an accident.

---

## 11. Current Default Checkpoint

`aideen-memory-deq.py` defaults are now the validated FPM checkpoint:

```text
steps default            = 2000
batch_size default       = 8
seq_len default          = 128
d_model default          = 128
deq_iters                = 8
deq_beta                 = 0.7
memory_scale             = 0.08
memory_decay_min         = 0.10
memory_decay_max         = 0.95
memory_read_gate_init    = -1.0
memory_write_scale_init  = -3.0
u_l2_weight              = 0.03
```

`u_l2_weight=0.03` is part of the checkpoint because it keeps `u` in the role of correction rather than allowing it to dominate `P` during longer runs.

---

## 12. Validation Snapshot

Corpus:

```text
corpora/corpus_fineweb_edu_50mb.txt
```

Common run shape:

```text
batch_size=8
seq_len=128
d_model=128
deq_iters=8
deq_beta=0.7
memory_scale=0.08
u_l2_weight=0.03
```

### 12.1 FPM Versus No-Memory At 16000 Steps

| run | seed | eval_stateful | top1 | target_prob | deq_residual | u_to_proposal_ratio |
|---|---:|---:|---:|---:|---:|---:|
| no_memory | 0 | 1.5044 | 0.5539 | 0.43893 | 0.004319 | 0.324684 |
| FPM | 0 | 1.4698 | 0.5636 | 0.45369 | 0.002725 | 0.298722 |
| no_memory | 1 | 1.5102 | 0.5515 | 0.43944 | 0.004355 | 0.322688 |
| FPM | 1 | 1.4749 | 0.5597 | 0.45079 | 0.002877 | 0.296851 |

Interpretation:

- FPM improves loss and target probability on both checked seeds.
- FPM lowers residual on both checked seeds.
- `u_to_proposal_ratio` is lower at 16000 than no-memory, consistent with `u_l2_weight=0.03` preserving correction geometry.

### 12.2 Longer FPM Runs

| run | seed | step | eval_stateful | top1 | target_prob | deq_residual | u_to_proposal_ratio | memory_read_rms | memory_token_delta_rms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FPM | 0 | 16000 | 1.4698 | 0.5636 | 0.45369 | 0.002725 | 0.298722 | 0.039860 | 0.029172 |
| FPM | 0 | 32000 | 1.3708 | 0.5880 | 0.47383 | 0.002841 | 0.449476 | 0.044480 | 0.035996 |
| FPM | 2 | 16000 | 1.4764 | 0.5610 | 0.44947 | 0.002704 | 0.285954 | 0.042053 | 0.027888 |
| FPM | 2 | 32000 | 1.3771 | 0.5875 | 0.47306 | 0.002796 | 0.429655 | 0.044122 | 0.034486 |

Interpretation:

- Longer training continued improving loss and target probability.
- Residual remained controlled around `0.0027-0.0029`.
- `u_to_proposal_ratio` grows at 32000, but without the earlier failure pattern: loss improves, target probability improves, and residual does not drift upward catastrophically.
- Memory remains alive: `memory_read_rms` and `memory_token_delta_rms` do not collapse.

### 12.3 NanoGPT Comparison At 16000 Steps

| model | seed | params | eval_stateful / eval | top1 | target_prob | TPS |
|---|---:|---:|---:|---:|---:|---:|
| nanoGPT L2 | 0 | 443008 | 1.6883 | 0.5056 | 0.38127 | ~71100 |
| nanoGPT L2 | 1 | 443008 | 1.6920 | 0.5018 | 0.37710 | ~90942 |
| nanoGPT L3 | 0 | 639872 | 1.6594 | 0.5078 | 0.38909 | ~70504 |
| nanoGPT L3 | 1 | 639872 | 1.6575 | 0.5105 | 0.38862 | ~74700 |
| FPM | 0 | 544516 | 1.4698 | 0.5636 | 0.45369 | ~2476 |
| FPM | 1 | 544516 | 1.4749 | 0.5597 | 0.45079 | ~2636 |

Interpretation:

- FPM is much stronger per parameter on this byte-level setup.
- The current Python/MPS implementation is much slower. This is now mainly an implementation/performance problem, not evidence that the architecture is weak.

---

## 13. Structural Invariants

### Memory participates before prediction

Memory read is part of the fixed-point operator. It is not a post-DEQ backend applied only after `z*` already exists.

### Token-specific memory read

`memory_token_delta_rms` remains nonzero, so memory read varies token by token.

### Writer receives gradients from the main objective

Memory parameters affect current-token loss directly because memory read is inside `f_theta`.

### Memory geometry matches the DEQ state

Memory writes from:

```text
RMSNorm(P + u) + RMSNorm(C)
```

This keeps memory in the same representational geometry as the DEQ correction.

### Prediction and residual are measured together

FPM is accepted only when it improves prediction while preserving fixed-point stability. The validated checkpoint improves both against no-memory at 16000.

---

## 14. Current Weaknesses

### Cost

FPM is much slower than nanoGPT and slower than no-memory AIDEEN in the current Python/MPS implementation. The memory scan is recomputed inside each DEQ function evaluation. Future Rust/WGSL or fused GPU kernels should target this path.

### No exact long-context recall

The memory is O(1) per stream and compressed. It can carry long-range state, but it is not an exact KV-cache over all previous tokens.

### Seed 1 at 32000 is not yet checked

Seeds 0 and 2 are validated at 32000. Seed 1 is validated at 16000. This is enough for the current checkpoint, but not for a final claim.

### No no-memory 32000 baseline was run

The strongest direct no-memory comparison is at 16000. Longer FPM behavior is good, but a no-memory 32000 baseline would be needed for a perfectly symmetric long-run comparison.

### Python loop scan

The current implementation uses a Python loop over sequence length. It is correct for validation, but not final for performance.

---

## 15. Promotion Status

Current status:

```text
Default for aideen-memory-deq.py: yes
Default for global aideen.py: no
Ready for Rust/kernel optimization: not yet, but close enough to plan around
```

Reasoning:

- FPM shows consistent quality gains at 16000 on seeds 0 and 1.
- FPM continues improving at 32000 on seeds 0 and 2.
- Residual remains controlled.
- Memory remains active and token-differentiated.
- The implementation is still slow and should remain isolated from the clean no-memory baseline until performance and final defaults are settled.

---

## 16. Next Work

1. Keep `aideen-memory-deq.py` as the FPM checkpoint with simple defaults.
2. Keep `aideen.py` as the clean no-memory baseline until FPM is ready to become the main default.
3. Avoid more memory-family churn unless a concrete failure mode appears.
4. If more validation is needed, prefer one long seed-1 32000 run over broad new ablations.
5. For speed, move toward fused/parallel scan implementation after the architecture remains stable.
6. For federated training, preserve deterministic corpus splitting and comparable run headers before scaling experiments.
