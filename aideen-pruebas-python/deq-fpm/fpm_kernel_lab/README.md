# AIDEEN FPM Kernel Lab

This folder is a clean kernel workspace for the current Python FPM checkpoint.

It intentionally does not reuse old AIDEEN Rust/WGSL memory kernels. The only source of truth is:

```text
../aideen-memory-deq.py
```

## Goal

Build native kernels that reproduce the current Python FPM equations before any integration into training.

The first target is the FPM memory scan:

```text
u, proposal, context, memory_boundary -> read_seq, memory_seq
```

The second target is one full FPM core iteration:

```text
u, proposal, x, context, memory_boundary -> u_next, memory_seq
```

## Rules

- No architecture changes.
- No old shader reuse.
- No trainer integration before fixture equivalence passes.
- Python reference remains authoritative.
- Generated fixtures and run outputs are not committed unless explicitly requested.

## Validation Order

1. Export deterministic fixture from Python.
2. Validate CPU reference from fixture.
3. Implement fresh WGSL/Rust kernel against the fixture.
4. Compare `read_seq` and `memory_seq` against Python reference.
5. Only then consider integration into `aideen-memory-deq.py`.

## Current Kernel Shape

The WGSL memory scan is split into four portable stages:

1. `fpm_source_main`: compute `RMSNorm(proposal + u) + RMSNorm(context)` once.
2. `fpm_project_main`: compute key/value/decay/gate projections.
3. `fpm_scan_main`: recurrent per-channel scan across sequence.
4. `fpm_read_main`: normalize memory state and project readout.

This separation is intentional. A single dispatch cannot globally synchronize
all workgroups, and `read_t` needs the full vector `memory_t`.

## Latest Isolated Check

Fixture `B=8,T=128,D=128`:

```text
wgpu_read_max_abs   ~= 2.98e-8
wgpu_memory_max_abs ~= 6.71e-8
avg dispatch timing ~= 5.02 ms
scope               = encode_submit_gpu_wait_no_copyback
```

The timing excludes fixture IO, process startup, device creation, pipeline
creation, and CPU readback. It is a kernel-lab timing, not an end-to-end
training timing.

## GELU / erf Validation

AIDEEN uses PyTorch `nn.GELU()` default, which is the exact erf-form GELU:

```text
GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
```

WGSL has no builtin `erf`, so the lab includes a standalone `erf_gelu`
validation target before using GELU inside larger kernels.

Latest fixture against PyTorch exact GELU, `n=80018` over `[-20,20]`, dense
ranges and random normals:

```text
wgpu_erf_max_abs  ~= 4.58e-7
wgpu_erf_rms      ~= 1.10e-7
wgpu_gelu_max_abs ~= 4.77e-7
wgpu_gelu_rms     ~= 9.59e-8
avg dispatch      ~= 0.225 ms
```

Do not replace this with tanh-approx GELU unless the Python reference is changed
and revalidated as an explicit model change.

## Core Refinement Validation

The core refinement path is validated separately from memory scan. The fixture
exports `memory_read` from Python, then WGSL computes only:

```text
u, proposal, x, context, memory_read -> u_next
```

Latest checks:

```text
B=2,T=16,D=32:
  wgpu_u_next_max_abs ~= 4.84e-8
  avg dispatch         ~= 0.65 ms

B=8,T=128,D=128:
  wgpu_u_next_max_abs ~= 1.01e-7
  avg dispatch         ~= 12.96 ms
```

This confirms that exact-GELU, branch normalization, dynamic channel scale,
causal depthwise refinement, and DEQ update math match the Python reference.

## Integrated Core Step Validation

The integrated runner keeps `read_seq` on GPU:

```text
memory_scan WGSL -> GPU-to-GPU copy of read_seq -> core_refine WGSL
```

It only copies back after both kernels finish, for validation.

Latest checks:

```text
B=2,T=16,D=32:
  wgpu_u_next_max_abs     ~= 4.84e-8
  wgpu_memory_seq_max_abs ~= 3.73e-8
  wgpu_memory_read_max_abs~= 1.16e-8
  avg dispatch            ~= 0.94 ms

B=8,T=128,D=128:
  wgpu_u_next_max_abs     ~= 1.08e-7
  wgpu_memory_seq_max_abs ~= 7.45e-8
  wgpu_memory_read_max_abs~= 3.35e-8
  avg dispatch            ~= 16.54 ms
  scope                   = memory_scan_gpu_to_gpu_copy_core_refine_gpu_wait_no_cpu_copyback
```

This validates the first GPU-only handoff boundary. The next migration target is
one full DEQ solve step loop around this integrated core step, still behind the
kernel lab and still compared against Python fixtures before trainer integration.

## Fixed-Point Solve Validation

The solve fixture matches `torchdeq` in inference mode:

```text
torchdeq.eval()
solver_return = lowest_abs_per_batch
```

This matters because `torchdeq.fixed_point_iter` returns the lowest-residual
estimate, not necessarily the final iteration. The WGSL solve runner therefore
tracks `lowest_u` and `lowest_memory_seq` while iterating the integrated core
step.

Latest checks:

```text
B=2,T=16,D=32,deq_iters=8:
  wgpu_u_star_max_abs         ~= 6.71e-8
  wgpu_memory_seq_star_max_abs~= 3.35e-8
  avg solve dispatch          ~= 6.08 ms

B=8,T=128,D=128,deq_iters=8:
  wgpu_u_star_max_abs         ~= 1.64e-7
  wgpu_memory_seq_star_max_abs~= 6.71e-8
  avg solve dispatch          ~= 89.39 ms
  scope                       = full_fixed_point_loop_gpu_wait_no_cpu_copyback
```

The solve-control path now computes residual partial sums in parallel and copies
the selected `lowest_u` / `lowest_memory_seq` in parallel when a batch improves.
This preserves the `torchdeq` lowest-residual return semantics while avoiding
the previous serial tensor copy in the control shader.

The next migration target is the real context precompute path:

```text
proposal, x -> precomputed_context
```

## Context Precompute Validation

The context kernel reproduces:

```text
proposal, x -> p_proj(RMSNorm(proposal)) + x_proj(RMSNorm(x)) -> causal KV read -> context
```

Latest checks:

```text
B=2,T=16,D=32:
  wgpu_context_max_abs ~= 1.12e-8
  avg dispatch         ~= 0.63 ms

B=8,T=128,D=128:
  wgpu_context_max_abs ~= 2.98e-8
  avg dispatch         ~= 5.47 ms
  scope                = context_precompute_gpu_wait_no_copyback
```

The current solve fixture can now be connected to WGSL-produced context instead
of fixture-provided context. That is the next GPU-GPU integration boundary.
