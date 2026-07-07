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

## Context + Fixed-Point Solve Integration

The integrated runner computes context on GPU and feeds it into the fixed-point
solve buffers without CPU readback:

```text
proposal, x
  -> context WGSL
  -> GPU-to-GPU copy into memory/core context slots
  -> memory scan + core refine + solve control WGSL
  -> lowest-residual u_star, memory_seq_star
```

The solve fixture exporter supports:

```text
--context-mode random      # fixture-provided context, useful for isolated solve
--context-mode precompute  # Python core.precompute_context(proposal, x)
```

Latest integrated checks with `--context-mode precompute`:

```text
B=2,T=16,D=32,deq_iters=8:
  wgpu_u_star_max_abs         ~= 9.50e-8
  wgpu_memory_seq_star_max_abs~= 6.71e-8
  avg integrated dispatch     ~= 3.22 ms

B=8,T=128,D=128,deq_iters=8:
  wgpu_u_star_max_abs         ~= 2.01e-7
  wgpu_memory_seq_star_max_abs~= 1.28e-7
  avg integrated dispatch     ~= 131.31 ms
  scope                       = full_fixed_point_loop_gpu_wait_no_cpu_copyback
```

For timing, compare integrated context+solve only against `core_solve` on the
same precomputed-context fixture. On the latest B=8,T=128,D=128 fixture,
`core_solve` measured about 126.84 ms, so the context integration adds about
4.5 ms while preserving numerical equivalence.

## Proposal Network Validation

The proposal runner reproduces the first model stage:

```text
tokens
  -> embedding x
  -> RMSNorm(x)
  -> causal depthwise local conv
  -> GELU-exact point projection
  -> MLP with GELU-exact
  -> output RMSNorm
  -> proposal
```

The WGSL path keeps the exact-GELU contract by using the validated high-precision
`erf` approximation instead of switching to tanh-GELU.

Latest checks:

```text
B=2,T=16,D=32:
  wgpu_x_max_abs        = 0.0
  wgpu_proposal_max_abs ~= 4.77e-7
  avg dispatch          ~= 0.74 ms

B=8,T=128,D=128:
  wgpu_x_max_abs        = 0.0
  wgpu_proposal_max_abs ~= 1.43e-6
  avg dispatch          ~= 7.13 ms
  scope                 = proposal_gpu_wait_no_copyback
```

This means the migrated path now covers:

```text
tokens -> proposal -> context -> fixed-point solve
```

The next integration boundary is to connect `proposal` outputs to `context` and
`solve` buffers entirely on GPU.

## Full Tokens-To-Solve Validation

The full solve runner connects the validated kernels without CPU readback:

```text
tokens
  -> proposal WGSL
  -> GPU-to-GPU copies into context/core/memory inputs
  -> context WGSL
  -> GPU-to-GPU copies into core/memory context slots
  -> memory scan + core refine + solve control WGSL
  -> lowest-residual u_star, memory_seq_star
```

Latest checks:

```text
B=2,T=16,D=32,deq_iters=8:
  wgpu_x_max_abs              = 0.0
  wgpu_proposal_max_abs       ~= 4.77e-7
  wgpu_context_max_abs        ~= 1.30e-8
  wgpu_u_star_max_abs         ~= 7.82e-8
  wgpu_memory_seq_star_max_abs~= 5.22e-8

B=8,T=128,D=128,deq_iters=8:
  wgpu_x_max_abs              = 0.0
  wgpu_proposal_max_abs       ~= 1.43e-6
  wgpu_context_max_abs        ~= 2.98e-8
  wgpu_u_star_max_abs         ~= 1.79e-7
  wgpu_memory_seq_star_max_abs~= 1.34e-7
  avg integrated dispatch     ~= 154.09 ms
  scope                       = tokens_proposal_context_fixed_point_loop_gpu_wait_no_cpu_copyback
```

The full runner now includes the final `z_star = proposal + u_star`,
`final_norm`, tied `lm_head` logits path, and stable cross-entropy loss.
Backward and optimizer remain the next boundaries before any trainer
replacement.

## Logits Head Validation

The logits runner validates the output path:

```text
proposal, u_star
  -> z_star = proposal + u_star
  -> final RMSNorm
  -> tied lm_head using embedding weights
  -> logits
```

Latest checks:

```text
B=2,T=16,D=32,V=256:
  wgpu_z_star_max_abs = 0.0
  wgpu_logits_max_abs ~= 4.77e-6
  avg dispatch        ~= 0.48 ms

B=8,T=128,D=128,V=256:
  wgpu_z_star_max_abs = 0.0
  wgpu_logits_max_abs ~= 2.67e-5
  avg dispatch        ~= 3.34 ms
  scope               = logits_gpu_wait_no_copyback
```

The next boundary is integrating logits into the full runner after solve, then
adding loss metrics. Optimizer/backward remains out of scope until forward
equivalence is complete.

## Cross-Entropy Loss Validation

The loss runner validates stable next-token cross entropy:

```text
logits, targets
  -> per-token loss = logsumexp(logits_t) - logits_t[target_t]
  -> mean loss
```

Latest checks:

```text
B=2,T=16,V=256:
  wgpu_loss_per_token_max_abs ~= 1.91e-6
  wgpu_loss_max_abs           ~= 9.54e-7
  avg dispatch                ~= 0.69 ms

B=8,T=128,V=256:
  wgpu_loss_per_token_max_abs ~= 1.91e-6
  wgpu_loss_max_abs           ~= 1.91e-6
  avg dispatch                ~= 0.78 ms
  scope                       = loss_gpu_wait_no_copyback
```

The next boundary is integrating loss into the full tokens-to-logits runner.
Backward/optimizer are still intentionally excluded.

## Backward Phase 1: Cross-Entropy Gradient

The first migrated backward boundary is local and closed-form:

```text
loss = mean(cross_entropy(logits, targets))
dL/dlogits = (softmax(logits) - one_hot(targets)) / (batch * seq_len)
```

This is intentionally validated before any DEQ adjoint work so later backward
bugs cannot be confused with loss/logits-gradient mistakes.

Latest checks:

```text
B=2,T=16,V=256:
  wgpu_grad_logits_max_abs ~= 5.59e-9

B=8,T=128,V=256:
  wgpu_grad_logits_max_abs ~= 1.22e-9
```

Forward loss outputs remain validated in the same runner.

## Backward Phase 2: Logits Head And Final RMSNorm

The second backward boundary validates the local chain:

```text
grad_logits
  -> tied lm_head backward
  -> final RMSNorm backward
  -> grad_z_star
```

It also validates parameter gradients for:

```text
embedding_weight  # tied lm_head weight
final_norm_weight
```

Latest checks:

```text
B=2,T=16,D=32,V=256:
  wgpu_grad_z_star_max_abs           ~= 8.94e-8
  wgpu_grad_final_norm_weight_max_abs~= 3.58e-7
  wgpu_grad_embedding_weight_max_abs ~= 4.47e-8

B=8,T=128,D=128,V=256:
  wgpu_grad_z_star_max_abs           ~= 2.98e-8
  wgpu_grad_final_norm_weight_max_abs~= 1.79e-6
  wgpu_grad_embedding_weight_max_abs ~= 8.94e-8
```

This is still local backward, not the DEQ adjoint. The next boundary is the
split `z_star = proposal + u_star`, then the implicit/adjoint path for `u_star`.

## Full Tokens-To-Loss Validation

The full runner validates the current forward training path:

```text
tokens, targets, memory_boundary
  -> proposal
  -> context
  -> fixed-point solve returning lowest_u and memory_seq
  -> logits
  -> stable cross-entropy loss
```

Latest checks:

```text
B=2,T=16,D=32,V=256,deq_iters=8:
  wgpu_x_max_abs              = 0.0
  wgpu_proposal_max_abs       ~= 4.77e-7
  wgpu_context_max_abs        ~= 1.30e-8
  wgpu_z_star_max_abs         ~= 4.77e-7
  wgpu_logits_max_abs         ~= 5.72e-6
  wgpu_loss_per_token_max_abs ~= 7.63e-6
  wgpu_loss_max_abs           ~= 1.91e-6
  wgpu_u_star_max_abs         ~= 1.04e-7
  wgpu_memory_seq_star_max_abs~= 4.84e-8

B=8,T=128,D=128,V=256,deq_iters=8:
  wgpu_x_max_abs              = 0.0
  wgpu_proposal_max_abs       ~= 1.43e-6
  wgpu_context_max_abs        ~= 2.98e-8
  wgpu_z_star_max_abs         ~= 1.43e-6
  wgpu_logits_max_abs         ~= 5.34e-5
  wgpu_loss_per_token_max_abs ~= 5.34e-5
  wgpu_loss_max_abs           ~= 7.63e-6
  wgpu_u_star_max_abs         ~= 1.79e-7
  wgpu_memory_seq_star_max_abs~= 1.50e-7
  avg integrated dispatch     ~= 103.66 ms
  scope                       = tokens_proposal_context_fixed_point_loop_gpu_wait_no_cpu_copyback
```

The next migration phase is no longer forward math; it is either backward /
optimizer equivalence or trainer integration behind an explicit switch.

## Backward Modes Contract

The Python lab currently trains through TorchDEQ `DEQSliced` with default
`grad=1` and without `ift=True`. Therefore the migration default is:

```text
backward_mode = phantom_1
```

Training semantics:

```text
1. solve fixed point without gradient
2. detach lowest-residual joint state
3. apply f_theta once with gradient tracking
4. compute logits/loss from that one-step phantom state
```

This is intentionally different from eval/inference semantics:

```text
eval logits use lowest_u directly
train logits use phantom_1_u = f_theta(lowest_joint).u
```

Future experimental modes are reserved but not default:

```text
phantom_k   # k unrolled f_theta applications after detached solve
ift_picard  # implicit/Picard adjoint, changes training math and needs runs
```

Do not swap `phantom_1` for `ift_picard` during migration. That would be an
architecture/training-dynamics experiment, not a faithful Rust/WGSL port.

`full_solve` exposes this distinction explicitly:

```bash
cargo run --bin full_solve -- ../fixtures/full_mode --backward-mode eval
cargo run --bin full_solve -- ../fixtures/full_mode --backward-mode phantom_1
cargo run --bin full_solve -- ../fixtures/full_mode --backward-mode phantom_k --phantom-steps 2
```

When `backward_mode != eval`, the runner compares against fixture references
prefixed with `train_`:

```text
train_z_star
train_logits
train_loss_per_token
train_loss
train_u_star
train_memory_seq_star
```

The fixture `phantom_steps` metadata must match the requested `--phantom-steps`.
This prevents validating a `phantom_k` runner against a fixture generated with a
different unroll count.

Current validation:

```text
B=2,T=16,D=32,V=256,phantom_1:
  train_z_star max_abs          ~= 4.77e-7
  train_logits max_abs          ~= 5.72e-6
  train_loss_per_token max_abs  ~= 7.63e-6
  train_loss max_abs            ~= 1.91e-6
  train_u_star max_abs          ~= 8.94e-8
  train_memory_seq_star max_abs ~= 4.47e-8

B=2,T=16,D=32,V=256,phantom_k,k=2:
  train_z_star max_abs          ~= 4.77e-7
  train_logits max_abs          ~= 5.72e-6
  train_loss_per_token max_abs  ~= 7.63e-6
  train_loss max_abs            ~= 3.81e-6
  train_u_star max_abs          ~= 9.69e-8
  train_memory_seq_star max_abs ~= 5.87e-8
```

`ift_picard` is recognized by the runner but intentionally errors until the
actual implicit-adjoint kernels exist. Treating it as `phantom_1` would hide a
training-math change.

## Core Backward Fixture

`export_core_backward_fixture.py` exports the PyTorch-autograd oracle for one
application of `ResidualCoordinateCore.forward`:

```text
u_next, memory_seq = core(
    u,
    proposal,
    x,
    precomputed_context=context,
    memory_boundary=boundary,
)
objective = sum(u_next * grad_u_next)
```

The fixture intentionally treats `memory_read` as part of the core computation,
not as an external input, because `phantom_1` sends loss gradient through the
core call and therefore through the memory scan used inside that call.

Exported gradient references include:

```text
grad_u
grad_proposal
grad_x
grad_context
grad_memory_boundary
grad_norm_*_weight
grad_u_conv_weight
grad_{u,p,x}_proj_weight
grad_refine_mlp_*_{weight,bias}
grad_lambda_logit
grad_scale_logit
grad_dynamic_channel_scale_{weight,bias}
grad_memory_{key,value,decay,gate,out}_weight
grad_memory_gate_bias
grad_memory_write_scale_logit
```

This fixture is the contract for the next backward-kernel phase. It does not
change model behavior; it only freezes the exact PyTorch gradients that WGSL
must match.

## Core `u_next` Backward Kernel

`export_core_unext_backward_fixture.py` and
`rust_runner/src/bin/core_unext_backward.rs` validate the final local stage of
one core step:

```text
candidate = lambda * u
          + base_scale * dynamic_channel_scale(h_mean) * RMSNorm(raw)
          + memory_read
u_next    = (1 - deq_beta) * u + deq_beta * candidate
```

Validated gradients:

```text
grad_u
grad_raw
grad_h_mean
grad_memory_read
grad_lambda_logit
grad_scale_logit
grad_dynamic_channel_scale_weight
grad_dynamic_channel_scale_bias
```

Current validation:

```text
B=2,T=16,D=32:
  u_next max_abs                         ~= 2.98e-8
  grad_u max_abs                         ~= 9.31e-10
  grad_raw max_abs                       ~= 9.31e-10
  grad_lambda_logit max_abs              ~= 4.42e-9
  grad_scale_logit max_abs               ~= 1.16e-10
  grad_dynamic_channel_scale_weight      ~= 2.18e-11
  grad_dynamic_channel_scale_bias        ~= 1.16e-10

B=8,T=128,D=128:
  u_next max_abs                         ~= 5.96e-8
  grad_u max_abs                         ~= 1.86e-9
  grad_raw max_abs                       ~= 2.79e-9
  grad_lambda_logit max_abs              ~= 6.15e-8
  grad_scale_logit max_abs               ~= 1.06e-6
  grad_dynamic_channel_scale_weight      ~= 2.62e-10
  grad_dynamic_channel_scale_bias        ~= 1.40e-9
```

The first WGSL version intentionally uses simple per-element reductions for
clarity and exactness. It is a correctness kernel, not the final optimized
kernel. Realistic dispatch is currently slow because each `(B,T,D)` element
recomputes row reductions independently; optimize only after the full backward
path is mathematically validated.

## Full Forward Matrix

`run_full_forward_matrix.py` consolidates the integrated forward contract across
edge and realistic fixtures:

```text
B=1,T=1,D=16,seed=0,boundary=zero
B=2,T=16,D=32,seed=0,boundary=random
B=8,T=128,D=128,seed=0,boundary=random
B=8,T=128,D=128,seed=1,boundary=random
B=8,T=128,D=128,seed=2,boundary=zero
```

All cases validate:

```text
x, proposal, context, z_star, logits, loss_per_token, loss, u_star, memory_seq_star
```

Latest matrix result: all cases pass WGSL f32 tolerance. Realistic cases stay in
the same numerical range as the single-case validation:

```text
proposal max_abs        ~= 1.43e-6
context max_abs         <= 2.98e-8
z_star max_abs          ~= 1.43e-6
logits max_abs          <= 5.34e-5
loss_per_token max_abs  <= 5.34e-5
loss max_abs            <= 7.63e-6
u_star max_abs          <= 2.05e-7
memory_seq_star max_abs <= 1.72e-7
```

Generated fixtures are removed by default; Rust `target/` is kept unless
`--clean-target` is passed so repeated validation does not pay recompilation.

## Full Tokens-To-Logits Validation

The full runner now validates:

```text
tokens
  -> proposal
  -> context
  -> fixed-point solve returning lowest_u
  -> z_star = proposal + lowest_u
  -> final RMSNorm
  -> tied lm_head logits
```

Important: logits use `lowest_u` from solve-control state, not the final
iteration output, preserving the `torchdeq.eval()` lowest-residual contract.

Latest checks:

```text
B=2,T=16,D=32,V=256,deq_iters=8:
  wgpu_x_max_abs              = 0.0
  wgpu_proposal_max_abs       ~= 4.77e-7
  wgpu_context_max_abs        ~= 1.30e-8
  wgpu_z_star_max_abs         ~= 4.77e-7
  wgpu_logits_max_abs         ~= 4.77e-6
  wgpu_u_star_max_abs         ~= 7.82e-8
  wgpu_memory_seq_star_max_abs~= 5.22e-8

B=8,T=128,D=128,V=256,deq_iters=8:
  wgpu_x_max_abs              = 0.0
  wgpu_proposal_max_abs       ~= 1.43e-6
  wgpu_context_max_abs        ~= 2.98e-8
  wgpu_z_star_max_abs         ~= 1.43e-6
  wgpu_logits_max_abs         ~= 4.58e-5
  wgpu_u_star_max_abs         ~= 1.79e-7
  wgpu_memory_seq_star_max_abs~= 1.34e-7
  avg integrated dispatch     ~= 105.87 ms
  scope                       = tokens_proposal_context_fixed_point_loop_gpu_wait_no_cpu_copyback
```
