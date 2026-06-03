# AIDEEN Fenix

Minimal Mamba+DEQ language-model experiment for architecture comparison.

```text
X_b = embed(tokens_b)
Y_b, S_next = mamba_temporal(X_b, S_prev)
Z_star = deq_solve(lambda Z: deq_core(Z, Y_b))
logits = lm_head(Z_star)
```

Implementation choices:

- `mambapy.MambaBlock` provides the temporal Mamba block.
- `torchdeq` provides the fixed-point solver for DEQ variants.
- Fenix compares DEQ-only temporal mixing, Mamba-only, Mamba+DEQ, Mamba+DEQ+post-MLP, Mamba+explicit-MLP, and Mamba+DEQ-token-mixer.

`mamba-ssm` was tested but is not usable in this local macOS/arm64 environment because its build path expects CUDA / `nvcc`. `mambapy` is used instead as the existing PyTorch Mamba implementation that runs locally.

This folder intentionally excludes FPM, prototype memory, fast memory, relation slots, remote experts/FFI, retrieval, and consolidation.

## Variants

`--model-variant deq_only_temporal`:

```text
tokens -> embedding -> causal multi-dilation DEQ temporal core -> norm -> lm_head
```

This variant has no Mamba block and no post-DEQ MLP. It is the clean test for
whether the fixed-point operator itself can learn useful sequential structure.

`--model-variant deq_only_temporal_v2`:

```text
tokens -> embedding -> causal multi-dilation DEQ temporal core over x and z -> norm -> lm_head
```

V2 keeps the DEQ-only setup, but adds a direct causal temporal path from the
input embeddings into the fixed-point operator. It is intended to test whether
`x -> temporal conv -> equilibrium` improves over the V1 baseline.

`--model-variant deq_only_temporal_v3`:

```text
tokens -> embedding -> V2 temporal paths -> normalized candidate -> norm -> lm_head
```

V3 keeps the V2 `z` and `x` temporal paths, but avoids a global `tanh` over the
whole candidate. It applies `tanh` only to the MLP delta and normalizes
`base + gated_delta` with `RMSNorm`.

`--model-variant mamba_only`:

```text
tokens -> embedding -> MambaTemporal -> norm -> lm_head
```

`--model-variant mamba_deq`:

```text
tokens -> embedding -> MambaTemporal -> DEQ local core -> norm -> lm_head
```

`--model-variant mamba_deq_mlp`:

```text
tokens -> embedding -> MambaTemporal -> DEQ local core -> residual MLP stack -> norm -> lm_head
```

Controls: `--post-deq-mlp-layers`, `--post-deq-mlp-mult`.

`--model-variant mamba_mlp`:

```text
tokens -> embedding -> MambaTemporal -> residual MLP stack -> norm -> lm_head
```

Controls: `--mlp-layers`, `--mlp-mult`.

`--model-variant mamba_deq_mixer`:

```text
tokens -> embedding -> MambaTemporal -> DEQ mixer core -> norm -> lm_head
```

The mixer core adds causal depthwise temporal convolution inside the DEQ equation.
Control: `--deq-mixer-kernel-size`.

## State Modes

`--val-frac 0.1` reserves the tail of the corpus for validation. Training batches use
`train_tokens`; `eval_random_loss` and `eval_stateful_loss` use `val_tokens`.

`--device auto` prefers MPS, then CUDA, then CPU. If the selected MPS path fails
the model smoke check, training falls back to CPU. Use `--device cpu` when you
want a deterministic local baseline without backend changes.

`--batch-mode random` samples unrelated windows. Mamba state and DEQ warm state are reset every batch.

`--batch-mode contiguous` uses `ContiguousStreamBatcher`: each batch row is an independent corpus stream with its own cursor. It never wraps with `%` when constructing sequences. If a stream reaches the corpus end, that row resets to a valid start and its recurrent states are zeroed with `reset_mask`. For Mamba variants this mode carries Mamba recurrent state and therefore requires non-overlapping windows (`stream_advance >= seq_len`). For `deq_only_temporal`, there is no Mamba state; only DEQ warm state can cross windows if enabled.

`--batch-mode overlap_deq` also uses contiguous overlapped windows, but Mamba runs zero-cache/parallel for each window. Only DEQ warm state crosses block boundaries. Use this mode for `--deq-warm-mode shifted` with `stream_advance < seq_len`.

`--stream-advance 0` advances by `seq_len`. Set a positive value for overlapping windows.

`--deq-warm-mode none` starts DEQ from zeros.

`--deq-warm-mode previous_z` uses the previous block `Z_star` as the next initial state when shape-compatible. This is numerical warm start, not semantic memory.

`--deq-warm-mode shifted` shifts previous `Z_star` left by `stream_advance` token positions and zeros the tail. This only makes sense for overlapping contiguous blocks where `stream_advance < seq_len`.

Warm start is disabled automatically in `--batch-mode random`. If `shifted` is
requested with `stream_advance >= seq_len`, the trainer prints a warning and
uses `none` instead of silently falling back to a zero warm start.

Overlapping windows with Mamba recurrent state are invalid because the cache
would process repeated tokens twice. The trainer rejects
`--batch-mode contiguous --stream-advance < seq_len`; use
`--batch-mode overlap_deq` for overlapped DEQ warm-start experiments.

For non-DEQ variants (`mamba_only`, `mamba_mlp`), DEQ warm state is ignored and
the trainer prints a warning if `--deq-warm-mode` is not `none`.

## Environment

```bash
cd /Users/sergiosolis/Programacion/AIDEEN-deq-only
.venv/bin/pip install -r aideen-fenix/requirements.txt
```

## Comparison Runs

```bash
cd /Users/sergiosolis/Programacion/AIDEEN-deq-only/aideen-fenix

../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode random --model-variant deq_only_temporal --deq-iters 8 --deq-beta 0.5 --eval-every 200 --val-frac 0.1 --device cpu

../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode random --model-variant deq_only_temporal_v2 --deq-iters 8 --deq-beta 0.5 --eval-every 200 --val-frac 0.1 --device cpu

../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode random --model-variant deq_only_temporal_v3 --deq-iters 8 --deq-beta 0.5 --eval-every 200 --val-frac 0.1 --device cpu

../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode contiguous --model-variant mamba_only --eval-every 200 --eval-stateful --val-frac 0.1 --device cpu

../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode contiguous --model-variant mamba_deq --deq-warm-mode none --eval-every 200 --eval-stateful --val-frac 0.1 --device cpu

../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode contiguous --model-variant mamba_deq_mlp --deq-iters 4 --deq-beta 0.5 --post-deq-mlp-layers 1 --post-deq-mlp-mult 4 --deq-warm-mode none --eval-every 200 --eval-stateful --val-frac 0.1 --device cpu

../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode contiguous --model-variant mamba_mlp --mlp-layers 2 --eval-every 200 --eval-stateful --val-frac 0.1 --device cpu

../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode contiguous --model-variant mamba_deq_mixer --deq-warm-mode none --eval-every 200 --eval-stateful --val-frac 0.1 --device cpu
```

Only after the base comparison, try overlapping DEQ warm-start with zero-cache Mamba:

```bash
../.venv/bin/python train.py --corpus ../aideen-bench/tinyshakespeare.txt --steps 2000 --batch-mode overlap_deq --model-variant mamba_deq --deq-warm-mode shifted --stream-advance 16 --eval-every 200 --eval-stateful --val-frac 0.1 --device cpu
```

## Useful Diagnostics

- `params_total`, `params_trainable`
- `tok_per_sec`
- `eval_random_loss`, `eval_stateful_loss`
- `deq_residual`, `deq_nstep` for DEQ variants
- `z_star_rms` for the DEQ equilibrium state
- `head_input_rms` for the tensor passed to `final_norm/lm_head`
- `core_input_rms` for the tensor injected into the DEQ core
- `mamba_step_equivalence rms_diff` with `--check-mamba-step-equivalence`
