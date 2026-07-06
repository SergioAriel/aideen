# AIDEEN Lab Notes

## Current Clean Files

The active Python checkpoint is intentionally split into two files:

- `aideen.py`: clean no-memory residual-coordinate DEQ baseline.
- `aideen-memory-deq.py`: Fixed Point Memory (FPM) checkpoint.

Old lab files and rejected experiment run directories were archived locally in:

```text
archived_old_runs_20260706_181528.tar.gz
```

The archive is a local backup, not a training artifact that should drive future defaults.

---

## `aideen.py`: No-Memory Baseline

Architecture:

```text
tokens
  -> embedding x
  -> proposal P(x)
  -> fixed causal core context C(P, x)
  -> DEQ over correction u
  -> z* = P(x) + u*
  -> lm_head
```

Default properties:

- no recurrent memory;
- no post-DEQ adapter;
- no backend readout;
- no slot memory;
- no experimental architecture switches enabled by default.

Header identity:

```text
architecture=no_memory_residual_deq
output_path=z_star_to_lm_head
experimental_flags=none
```

---

## `aideen-memory-deq.py`: Fixed Point Memory Checkpoint

Architecture:

```text
tokens
  -> embedding x
  -> proposal P(x)
  -> fixed causal core context C(P, x)
  -> DEQ over joint state [u, m_seq]
  -> z* = P(x) + u*
  -> lm_head
```

Persistent memory:

```text
M_prev -> memory_scan(u_i, P, C, M_prev) inside f_theta -> M_next = last(m_seq*)
```

Current default calibration:

```text
deq_iters=8
deq_beta=0.7
memory_scale=0.08
memory_decay_min=0.10
memory_decay_max=0.95
memory_read_gate_init=-1.0
memory_write_scale_init=-3.0
u_l2_weight=0.03
```

Header identity:

```text
architecture=fpm_joint_memory
output_path=z_star_to_lm_head
experimental_flags=none
```

---

## Why FPM Replaced The Older Memory Attempts

Older memory attempts repeatedly failed at the read/injection interface:

- post-DEQ readouts could improve prediction but made the DEQ less responsible;
- external memory reads often acted too globally or too weakly;
- additive memory context tended to be either ignored or geometrically disruptive;
- cache-like short memory helped locally but did not solve compact long-state integration.

The FPM checkpoint changes the ownership boundary:

```text
old weak pattern:
    DEQ produces z* -> memory/backend tries to rescue or modify prediction

current FPM pattern:
    memory read/write trajectory participates inside f_theta -> DEQ solves with memory
```

This is the main architectural result of the current phase.

---

## Validation Summary

At 16000 steps on `corpora/corpus_fineweb_edu_50mb.txt`, FPM improved over no-memory on checked seeds:

| run | seed | eval_stateful | target_prob | deq_residual |
|---|---:|---:|---:|---:|
| no_memory | 0 | 1.5044 | 0.43893 | 0.004319 |
| FPM | 0 | 1.4698 | 0.45369 | 0.002725 |
| no_memory | 1 | 1.5102 | 0.43944 | 0.004355 |
| FPM | 1 | 1.4749 | 0.45079 | 0.002877 |

At 32000 steps, FPM continued improving on seeds 0 and 2 while residual stayed controlled around `0.0028`.

NanoGPT comparison at 16000 shows FPM is much stronger per parameter in this setup, but much slower in Python/MPS.

---

## Current Policy

- Keep `aideen.py` as the clean no-memory baseline.
- Keep `aideen-memory-deq.py` as the FPM checkpoint.
- Do not add new memory families unless a concrete failure mode appears.
- Do not promote FPM into `aideen.py` until the team explicitly decides the memory checkpoint should become the global default.
- Future speed work should target the memory scan / DEQ loop with fused or specialized kernels after architecture stabilizes.

---

## Kernel Migration Pre-Step

Before writing Rust/WGSL kernels, the first invariant is isolated in:

```text
bench_fpm_memory_scan.py
```

Purpose:

- load `aideen-memory-deq.py` dynamically;
- generate deterministic tensors;
- compare current `ResidualCoordinateCore.memory_scan(...)` against a standalone functional implementation;
- report max/RMS difference and timing.

This script is not a new architecture. It is the equivalence harness for future kernel work.

Initial result after removing hot-path diagnostics from `f_theta`:

```text
B=8, T=128, D=128, device=mps
read_ok=1, seq_ok=1
reference_ms_mean ~= 21.1
functional_ms_mean ~= 21.4
```

Important finding:

Diagnostic tensor reductions with `.cpu()` were previously being computed inside repeated DEQ function evaluations. That synchronized MPS during the hot path. Metrics are now gated by `collect_stats` and collected only for logging/diagnostic passes.

Second migration harness:

```text
bench_fpm_core_iteration.py
```

Purpose:

- compare one full `ResidualCoordinateCore.forward(...)` iteration against a standalone functional implementation;
- validate `u_next` and `memory_seq` exactly;
- define the likely future fused-kernel boundary: memory scan + branch/refine update.

Initial result:

```text
B=8, T=128, D=128, device=mps
u_ok=1, seq_ok=1
reference_ms_mean ~= 21.8
functional_ms_mean ~= 19.7
```

Interpretation: one full core iteration costs roughly the same order as memory scan alone, so the recurrent memory scan is the dominant kernel target.
