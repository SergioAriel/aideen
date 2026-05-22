# Associative Memory Search Memo
Date: 2026-05-22
Related issues: #33 closed, #51 open

## Purpose
This memo defines the current search space for associative-memory redesign without declaring a winner prematurely.

The immediate lesson from #33 is not "serialization is best" and not "parallel token congruence is best". The real conclusion is narrower:

- several local failure hypotheses were ruled out
- the remaining bottleneck is upstream of any small tuning fix
- we still do not have a stable, well-defined answer to: **what object does the model actually need to memorize?**

## What #33 established
Validated or mostly validated:
- cross-segment associative persistence can survive the boundary
- first-token / early-segment read is present
- persistent read branch had one real bug and it was fixed
- address/query geometry is not the dominant remaining bottleneck
- read winner selection and read pooling are not the dominant remaining bottleneck
- relational value mix with previous source is not the primary cause of failure
- reducing old-value keep alone does not fix the stored-bank selectivity problem

Observed remaining failure:
- ideal payload can still be highly selective
- stored `bank_value` becomes diffuse / weakly selective
- current bank representation does not preserve the identity needed by the benchmark strongly enough

## Important semantic mismatch
The current associative path is still described in token-local terms more than entity-local terms.

From the current code and trace:
- `w_k_assoc` is the durable bank key projection
- `w_q_assoc` is the associative read-query projection
- `w_v_assoc` is currently reserved for an older rank-value path and is **not** the main stored value path
- current write is conceptually:
  - `bank_key <- (1 - mass) bank_key + mass * key(source_{t-1})`
  - `bank_value <- (1 - mass) bank_value + mass * value(source_t)`

References:
- [fixed_point_memory_reasoning.rs](../../aideen-backbone/src/fixed_point_memory_reasoning.rs)
- [token_circuit_trace.txt](./token_circuit_trace.txt)

This means the architecture still assumes a fairly direct previous-source / current-source pair, even though real useful entities may not line up cleanly with subtoken serialization.

## What remains unresolved
We do not yet know which of these statements is correct:

1. The model really can memorize useful associations at token-serialization granularity, but the current bank format is too weak.
2. The model needs a more explicit representation of roles (`K`, `V`, query, answer, span, relation) before memory commit.
3. The model needs a parallel intra-window congruence stage that preserves token separation while discovering higher-level structure.
4. The model should memorize contextual states or span-level states rather than literal token-like values.
5. The correct answer is a combination of 2, 3, and 4.

## Non-negotiable requirements for any redesign
Any candidate must answer all of these:

1. **Memory object**: what exactly is being stored?
   - literal token identity
   - subtoken-composed span/entity state
   - role-conditioned state
   - relation/binding object
   - query-answer latent state

2. **Role separation**: how are `K`-like and `V`-like roles distinguished?
   - explicit
   - emergent
   - inferred from local temporal order

3. **Subtoken compatibility**: how does it handle cases where the useful object is not one token?

4. **Read contract**: what exactly does querying with `K` mean, and what must be recovered?

5. **GPU compatibility**: can the construction/read path be expressed with useful parallelism and bounded memory?

6. **Interference model**: if multiple associations are stored, where does interference live and how is it controlled?

## Candidate families still alive
No family is promoted yet.

### A. Token-serial memory with stronger internal representation
Examples:
- better bank value format
- recent/stable split
- multi-component bank value

Pros:
- local to current architecture
- lower implementation risk

Cons:
- may still memorize the wrong object if token-local serialization is not a useful unit

### B. Explicit role-structured memory
Examples:
- separate stored key/value roles
- explicit query/key/value fields
- role-conditioned commit/read

Pros:
- directly addresses semantic ambiguity of current path

Cons:
- still needs a definition of the right object to store

### C. Parallel intra-window congruence before commit
Examples:
- preserve token separation
- compute pairwise / groupwise congruence in parallel
- commit only after discovering structure

Pros:
- may build a cleaner memory object before storage
- aligns better with GPU parallelism than purely serial write decisions

Cons:
- adds a new stage and contract
- still must define what structure is being committed

### D. Relation/binding memory
Examples:
- `bind(K, V)`
- TPR / HRR / VSA-like relation storage

Pros:
- directly targets "store the relation, not only the content"

Cons:
- increases architectural complexity
- still depends on having meaningful roles and a clean object to bind

### E. State-level / span-level memory
Examples:
- memorize stabilized slot states, span states, or contextual answer states

Pros:
- may align better with what the model actually uses downstream

Cons:
- less interpretable than token-role memory
- requires a stronger contract with the reference implementation

## Current working rule
Do not select a redesign path by elegance alone.

Before implementing any architecture, we need a **Memory Contract** that states:
- what the model must preserve
- at what representational level it exists
- how read success is defined
- how that contract relates to the current code and any reference implementation

## Immediate next step
Issue #51 should begin with a design/contract pass, not with code changes.

Minimum deliverables:
1. Memory Contract draft
2. Correspondence map between current AIDEEN variables and the intended associative roles
3. Candidate comparison against the six non-negotiable requirements above

Only after that should we choose whether to prototype:
- a stronger bank format
- a role-structured memory
- a parallel congruence stage
- a binding-based memory
- or a state-level memory

## Implementation note: transition-memory V0 probe

The first implementation on `feature/assoc-transition-memory-v0` is intentionally a probe, not the final pre-solve memory conditioner.

Reason:
- The current serial token loop and `h_curr` lifecycle live inside `deq_slot_attn_unified_clean.wgsl`.
- A separate GPU stage cannot observe each token's `h_prev` before its DEQ solve without either splitting the monolithic forward pass or moving part of the token loop out of the shader.

Implemented V0 probe:
- Writes a separate transition memory after the solve from `H_next` and `S_in`.
- Reads the transition memory after solve and before pooling.
- Publishes the retrieved hint through the existing `AssocReadBuf` pooling path when `AIDEEN_ASSOC_TRANSITION_MEMORY=1`.
- Leaves default behavior off.

This validates whether the stored object `state/input -> solved transition` is measurable and stable before the larger surgery required for true pre-solve conditioning.

## Implementation note: inline transition-memory path

The experiment was moved beyond the initial post-solve probe.

When `AIDEEN_ASSOC_TRANSITION_MEMORY=1`:
- `PrevHStarBuf` becomes the previous solved-state carrier for the transition path.
- Assoc query/key source becomes `0.5 * (prev_h_star + x_t)` instead of literal previous token identity.
- Assoc value becomes a normalized latent transition payload derived from `z*_t` and `z*_t - prev_h_star`.
- The read happens inside `deq_slot_attn_unified_clean.wgsl` before the H update consumes `assoc_inj`, so it can affect the solve path.

The previous separate post-solve stage is now only a diagnostic probe, enabled by `AIDEEN_ASSOC_TRANSITION_PROBE=1`.
