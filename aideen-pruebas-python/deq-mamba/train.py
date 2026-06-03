from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from model import (
    FenixConfig,
    FenixDEQ,
    detach_deq_state,
    detach_mamba_state,
    reset_deq_state_rows,
    reset_mamba_state_rows,
)


def load_byte_tokens(path: Path) -> torch.Tensor:
    data = path.read_bytes()
    if not data:
        raise ValueError(f"empty corpus: {path}")
    return torch.tensor(list(data), dtype=torch.long)


def split_train_val(tokens: torch.Tensor, val_frac: float) -> Tuple[torch.Tensor, torch.Tensor]:
    val_frac = min(max(val_frac, 0.0), 0.9)
    split = int(tokens.numel() * (1.0 - val_frac))
    split = max(1, min(split, tokens.numel() - 1))
    return tokens[:split], tokens[split:]


def choose_device(requested: str) -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("requested --device mps but MPS is not available")
        return torch.device("mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested --device cuda but CUDA is not available")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device={requested}")


def place_model_on_device(model: FenixDEQ, device: torch.device) -> Tuple[FenixDEQ, torch.device]:
    try:
        model = model.to(device)
        with torch.no_grad():
            probe = torch.zeros(1, 1, dtype=torch.long, device=device)
            model(probe, use_recurrent_state=False, deq_warm_mode="none")
        return model, device
    except Exception as exc:
        if device.type == "mps":
            print(f"warning: MPS smoke failed ({exc}); falling back to cpu.")
            return model.cpu(), torch.device("cpu")
        raise


class ContiguousStreamBatcher:
    def __init__(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        seed: int = 0,
        stream_advance: int = 0,
    ):
        self.tokens = tokens.cpu()
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.stream_advance = seq_len if stream_advance <= 0 else stream_advance
        self.device = device
        self.token_count = int(tokens.numel())
        self.max_start = self.token_count - seq_len - 1
        if self.max_start <= 0:
            raise ValueError("corpus is too small for contiguous stream batching")
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        stride = max(1, self.max_start // batch_size)
        self.cursors = torch.tensor(
            [min(b * stride, self.max_start) for b in range(batch_size)],
            dtype=torch.long,
        )

    def _sample_start(self, row: int) -> int:
        random_start = int(torch.randint(0, self.max_start + 1, (1,), generator=self.generator))
        return (random_start + row * max(1, self.max_start // self.batch_size)) % (self.max_start + 1)

    def next(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows_x = []
        rows_y = []
        reset_mask = torch.zeros(self.batch_size, dtype=torch.bool)
        local = torch.arange(self.seq_len)

        for b in range(self.batch_size):
            cursor = int(self.cursors[b])
            if cursor + self.seq_len >= self.token_count - 1:
                cursor = self._sample_start(b)
                self.cursors[b] = cursor
                reset_mask[b] = True

            idx_x = cursor + local
            idx_y = cursor + local + 1
            rows_x.append(self.tokens[idx_x])
            rows_y.append(self.tokens[idx_y])
            self.cursors[b] += self.stream_advance

        return (
            torch.stack(rows_x).to(self.device),
            torch.stack(rows_y).to(self.device),
            reset_mask.to(self.device),
        )


def make_random_batch(
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = tokens.numel() - seq_len - 1
    if max_start <= 0:
        raise ValueError("corpus is too small for seq_len")
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([tokens[i : i + seq_len] for i in starts]).to(device)
    y = torch.stack([tokens[i + 1 : i + seq_len + 1] for i in starts]).to(device)
    return x, y


@torch.no_grad()
def evaluate_random_windows(
    model: FenixDEQ,
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    steps: int,
) -> Tuple[float, float]:
    was_training = model.training
    model.eval()
    total = 0.0
    for _ in range(steps):
        x, y = make_random_batch(tokens, batch_size, seq_len, device)
        logits, _, _, _ = model(x, use_recurrent_state=False, deq_warm_mode="none")
        loss = F.cross_entropy(logits.view(-1, model.cfg.vocab_size), y.reshape(-1))
        total += float(loss.cpu())
    if was_training:
        model.train()
    avg = total / max(1, steps)
    return avg, float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))


@torch.no_grad()
def evaluate_contiguous_streams(
    model: FenixDEQ,
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    steps: int,
    seed: int,
    stream_advance: int,
    *,
    use_recurrent_state: bool = True,
    has_deq: bool = False,
    deq_warm_mode: str = "none",
    warm_shift: int = 1,
) -> Tuple[float, float]:
    was_training = model.training
    model.eval()
    batcher = ContiguousStreamBatcher(
        tokens,
        batch_size,
        seq_len,
        device,
        seed=seed,
        stream_advance=stream_advance,
    )
    mamba_state = None
    deq_state = None
    total = 0.0
    for _ in range(steps):
        x, y, reset_mask = batcher.next()
        mamba_state = reset_mamba_state_rows(mamba_state, reset_mask) if use_recurrent_state else None
        deq_state = reset_deq_state_rows(deq_state, reset_mask) if has_deq else None
        logits, mamba_state, z_star, _ = model(
            x,
            state=mamba_state if use_recurrent_state else None,
            z_prev=deq_state if has_deq else None,
            use_recurrent_state=use_recurrent_state,
            deq_warm_mode=deq_warm_mode,
            warm_shift=warm_shift,
        )
        loss = F.cross_entropy(logits.view(-1, model.cfg.vocab_size), y.reshape(-1))
        total += float(loss.cpu())
        mamba_state = detach_mamba_state(mamba_state) if use_recurrent_state else None
        deq_state = detach_deq_state(z_star) if has_deq and deq_warm_mode != "none" else None
    if was_training:
        model.train()
    avg = total / max(1, steps)
    return avg, float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))


@torch.no_grad()
def generate(
    model: FenixDEQ,
    prompt: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    context_len: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    out = prompt.to(device=device, dtype=torch.long).view(1, -1)
    mamba_state = None

    if not model.has_mamba():
        generated = [int(v) for v in out[0].tolist()]
        for _ in range(max_new_tokens):
            context = torch.tensor(
                generated[-max(1, context_len):],
                dtype=torch.long,
                device=device,
            ).view(1, -1)
            logits, _, _, _ = model(
                context,
                use_recurrent_state=False,
                deq_warm_mode="none",
            )
            next_logits = logits[:, -1, :] / max(temperature, 1.0e-6)
            if top_k is not None and top_k > 0:
                vals, idx = torch.topk(next_logits, k=min(top_k, next_logits.shape[-1]), dim=-1)
                filtered = torch.full_like(next_logits, float("-inf"))
                filtered.scatter_(dim=-1, index=idx, src=vals)
                next_logits = filtered
            probs = torch.softmax(next_logits, dim=-1)
            generated.append(int(torch.multinomial(probs, num_samples=1).item()))
        if was_training:
            model.train()
        return torch.tensor(generated, dtype=torch.long)

    if out.shape[1] > 1:
        for t in range(out.shape[1] - 1):
            _, mamba_state, _, _ = model(
                out[:, t : t + 1],
                state=mamba_state,
                use_recurrent_state=True,
                deq_warm_mode="none",
            )
            mamba_state = detach_mamba_state(mamba_state)
    current = out[:, -1:]

    generated = [int(v) for v in out[0].tolist()]
    for _ in range(max_new_tokens):
        logits, mamba_state, _, _ = model(
            current,
            state=mamba_state,
            use_recurrent_state=True,
            deq_warm_mode="none",
        )
        mamba_state = detach_mamba_state(mamba_state)
        next_logits = logits[:, -1, :] / max(temperature, 1.0e-6)
        if top_k is not None and top_k > 0:
            vals, idx = torch.topk(next_logits, k=min(top_k, next_logits.shape[-1]), dim=-1)
            filtered = torch.full_like(next_logits, float("-inf"))
            filtered.scatter_(dim=-1, index=idx, src=vals)
            next_logits = filtered
        probs = torch.softmax(next_logits, dim=-1)
        current = torch.multinomial(probs, num_samples=1)
        generated.append(int(current.item()))

    if was_training:
        model.train()
    return torch.tensor(generated, dtype=torch.long)


def maybe_check_mamba_step_equivalence(
    model: FenixDEQ,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> None:
    if not model.has_mamba():
        print("warning: mamba_step_equivalence skipped because this variant has no Mamba block.")
        return
    x = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len), device=device)
    x_b = model.embed(x)
    assert model.mamba_temporal is not None
    rms = model.mamba_temporal.step_equivalence_rms(x_b)
    print(f"mamba_step_equivalence rms_diff={rms:.8f}")
    if rms > 1.0e-4:
        print("warning: Mamba parallel forward and recurrent step differ from zero-cache execution.")


def parameter_counts(model: FenixDEQ) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def resolve_deq_warm_start(
    requested_mode: str,
    *,
    has_deq: bool,
    batch_mode: str,
    stream_advance: int,
    seq_len: int,
    model_variant: str,
) -> Tuple[str, int]:
    if not has_deq:
        if requested_mode != "none":
            print(f"warning: deq_warm_mode={requested_mode} ignored for non-DEQ variant={model_variant}.")
        return "none", stream_advance
    if batch_mode == "random":
        if requested_mode != "none":
            print(f"warning: deq_warm_mode={requested_mode} disabled for random batch mode; using none.")
        return "none", stream_advance
    if requested_mode == "shifted" and stream_advance >= seq_len:
        print(
            "warning: deq_warm_mode=shifted disabled because "
            f"stream_advance={stream_advance} >= seq_len={seq_len}; using none."
        )
        return "none", stream_advance
    return requested_mode, stream_advance


def resolve_mamba_recurrent_state(batch_mode: str, stream_advance: int, seq_len: int) -> bool:
    if batch_mode == "contiguous" and stream_advance < seq_len:
        raise ValueError(
            "invalid temporal configuration: batch_mode=contiguous cannot use "
            f"Mamba recurrent state with overlapping windows "
            f"(stream_advance={stream_advance} < seq_len={seq_len}). "
            "Use --batch-mode overlap_deq for overlapped DEQ warm-start with zero-cache Mamba."
        )
    return batch_mode == "contiguous"


def save_checkpoint(model: FenixDEQ, opt: torch.optim.Optimizer, cfg: FenixConfig, args, step: int) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"fenix_{cfg.model_variant}_step{step}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": asdict(cfg),
            "step": step,
            "args": vars(args),
        },
        path,
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="AIDEEN Fenix Mamba+DEQ trainer")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stream-advance", type=int, default=0)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--mamba-d-state", type=int, default=64)
    parser.add_argument(
        "--model-variant",
        choices=(
            "mamba_only",
            "mamba_deq",
            "mamba_deq_mlp",
            "mamba_mlp",
            "mamba_deq_mixer",
            "deq_only_temporal",
            "deq_only_temporal_v2",
            "deq_only_temporal_v3",
        ),
        default="mamba_deq",
    )
    parser.add_argument("--mlp-layers", type=int, default=2)
    parser.add_argument("--mlp-mult", type=int, default=4)
    parser.add_argument("--post-deq-mlp-layers", type=int, default=1)
    parser.add_argument("--post-deq-mlp-mult", type=int, default=4)
    parser.add_argument("--deq-iters", type=int, default=8)
    parser.add_argument("--deq-tol", type=float, default=1.0e-4)
    parser.add_argument("--deq-beta", type=float, default=0.5)
    parser.add_argument("--deq-f-solver", default="fixed_point_iter")
    parser.add_argument("--deq-b-solver", default="fixed_point_iter")
    parser.add_argument("--deq-mixer-kernel-size", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument("--eval-stateful", action="store_true")
    parser.add_argument("--generate-every", type=int, default=0)
    parser.add_argument("--generate-len", type=int, default=200)
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--check-mamba-step-equivalence", action="store_true")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/fenix"))
    parser.add_argument(
        "--batch-mode",
        choices=("random", "contiguous", "overlap_deq"),
        default="random",
        help=(
            "random isolates windows; contiguous carries Mamba state across non-overlapping blocks; "
            "overlap_deq uses overlapped blocks with DEQ warm state but zero-cache Mamba"
        ),
    )
    parser.add_argument(
        "--deq-warm-mode",
        choices=("none", "previous_z", "shifted"),
        default="none",
        help="DEQ warm start mode; this is numerical continuity, not semantic memory",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    requested_device = choose_device(args.device)
    all_tokens = load_byte_tokens(args.corpus)
    train_tokens, val_tokens = split_train_val(all_tokens, args.val_frac)
    actual_stream_advance = args.seq_len if args.stream_advance <= 0 else args.stream_advance

    cfg = FenixConfig(
        vocab_size=256,
        d_model=args.d_model,
        model_variant=args.model_variant,
        mamba_d_state=args.mamba_d_state,
        deq_iters=args.deq_iters,
        deq_tol=args.deq_tol,
        deq_beta=args.deq_beta,
        deq_f_solver=args.deq_f_solver,
        deq_b_solver=args.deq_b_solver,
        deq_mixer_kernel_size=args.deq_mixer_kernel_size,
        mlp_layers=args.mlp_layers,
        mlp_mult=args.mlp_mult,
        post_deq_mlp_layers=args.post_deq_mlp_layers,
        post_deq_mlp_mult=args.post_deq_mlp_mult,
    )
    model = FenixDEQ(cfg)
    model, device = place_model_on_device(model, requested_device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    params_total, params_trainable = parameter_counts(model)
    has_deq = model.has_deq()
    has_mamba = model.has_mamba()
    has_post_deq_mlp = model.post_deq_mlp is not None
    use_recurrent_state = (
        resolve_mamba_recurrent_state(
            args.batch_mode,
            actual_stream_advance,
            args.seq_len,
        )
        if has_mamba
        else False
    )
    effective_deq_warm_mode, effective_warm_shift = resolve_deq_warm_start(
        args.deq_warm_mode,
        has_deq=has_deq,
        batch_mode=args.batch_mode,
        stream_advance=actual_stream_advance,
        seq_len=args.seq_len,
        model_variant=args.model_variant,
    )

    stream_batcher = (
        ContiguousStreamBatcher(
            train_tokens,
            args.batch_size,
            args.seq_len,
            device,
            seed=args.seed,
            stream_advance=actual_stream_advance,
        )
        if args.batch_mode in {"contiguous", "overlap_deq"}
        else None
    )

    print(
        "fenix_train "
        f"corpus={args.corpus} tokens={all_tokens.numel()} train_tokens={train_tokens.numel()} "
        f"val_tokens={val_tokens.numel()} val_frac={args.val_frac} device={device} requested_device={requested_device} "
        f"variant={args.model_variant} params_total={params_total} params_trainable={params_trainable} "
        f"batch={args.batch_size} seq_len={args.seq_len} stream_advance={actual_stream_advance} "
        f"d_model={args.d_model} mamba_d_state={args.mamba_d_state} "
        f"deq_iters={args.deq_iters} deq_beta={args.deq_beta} "
        f"deq_f_solver={args.deq_f_solver} deq_b_solver={args.deq_b_solver} "
        f"mlp_layers={args.mlp_layers} mlp_mult={args.mlp_mult} "
        f"post_deq_mlp_layers={args.post_deq_mlp_layers} post_deq_mlp_mult={args.post_deq_mlp_mult} "
        f"batch_mode={args.batch_mode} recurrent_state={use_recurrent_state} "
        f"has_deq={int(has_deq)} has_mamba={int(has_mamba)} has_post_deq_mlp={int(has_post_deq_mlp)} "
        f"requested_deq_warm_mode={args.deq_warm_mode} effective_deq_warm_mode={effective_deq_warm_mode} "
        f"effective_warm_shift={effective_warm_shift}"
    )
    if has_mamba:
        print("flow: X_b=embed(tokens_b) -> Y_b,S_next=mamba_temporal(X_b,S_prev) -> variant_head -> logits")
    else:
        print("flow: X_b=embed(tokens_b) -> Z_star=deq_solve(lambda Z: deq_temporal_core(Z,X_b)) -> logits")
    if args.batch_mode == "random" and has_mamba:
        print("note: random batches intentionally reset Mamba state to avoid cross-fragment contamination.")
    elif args.batch_mode == "random":
        print("note: random batches isolate windows; this variant has no Mamba recurrent state.")
    elif args.batch_mode == "overlap_deq":
        print("note: overlap_deq uses overlapped corpus windows with DEQ warm state; Mamba runs zero-cache per window.")
    elif not has_mamba:
        print("note: this variant has no Mamba block; contiguous windows keep only DEQ warm state if enabled.")
    else:
        print("note: contiguous streams carry per-row Mamba state over non-overlapping blocks; reset rows are zeroed and states are detached after each optimizer step.")

    if args.check_mamba_step_equivalence:
        maybe_check_mamba_step_equivalence(model, args.batch_size, min(args.seq_len, 16), device)

    running = 0.0
    running_count = 0
    last_log_time = time.perf_counter()
    mamba_state = None
    deq_state = None
    reset_rate = 0.0

    for step in range(1, args.steps + 1):
        if args.batch_mode == "random":
            x, y = make_random_batch(train_tokens, args.batch_size, args.seq_len, device)
            mamba_state = None
            deq_state = None
            reset_rate = 1.0
        else:
            assert stream_batcher is not None
            x, y, reset_mask = stream_batcher.next()
            reset_rate = float(reset_mask.float().mean().cpu())
            mamba_state = reset_mamba_state_rows(mamba_state, reset_mask) if use_recurrent_state else None
            deq_state = reset_deq_state_rows(deq_state, reset_mask) if has_deq else None

        logits, mamba_state, z_star, stats = model(
            x,
            state=mamba_state if use_recurrent_state else None,
            z_prev=deq_state if has_deq else None,
            use_recurrent_state=use_recurrent_state,
            deq_warm_mode=effective_deq_warm_mode,
            warm_shift=effective_warm_shift,
        )
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.reshape(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        mamba_state = detach_mamba_state(mamba_state) if use_recurrent_state else None
        deq_state = detach_deq_state(z_star) if has_deq and effective_deq_warm_mode != "none" else None

        running += float(loss.detach().cpu())
        running_count += 1
        if step % args.log_every == 0 or step == 1:
            now = time.perf_counter()
            elapsed = max(1.0e-9, now - last_log_time)
            tokens_processed = running_count * args.batch_size * args.seq_len
            tok_per_sec = tokens_processed / elapsed
            last_log_time = now
            avg = running / max(1, running_count)
            running = 0.0
            running_count = 0
            ppl = torch.exp(loss.detach()).clamp(max=1.0e6).item()
            print(
                f"step={step} loss={loss.item():.4f} ppl_proxy={ppl:.2f} "
                f"deq_abs={stats['deq_abs_lowest']:.6f} deq_rel={stats['deq_rel_lowest']:.6f} "
                f"deq_nstep={stats['deq_nstep']:.1f} deq_residual={stats['deq_residual_rms']:.6f} "
                f"z_rms={stats['z_rms']:.6f} z_star_rms={stats['z_star_rms']:.6f} "
                f"head_input_rms={stats['head_input_rms']:.6f} temporal_rms={stats['temporal_rms']:.6f} "
                f"core_input_rms={stats['core_input_rms']:.6f} "
                f"stateful={int(use_recurrent_state)} deq_warm_mode={effective_deq_warm_mode} "
                f"warm_shift={effective_warm_shift} "
                f"reset_rate={reset_rate:.3f} tok_per_sec={tok_per_sec:.1f} avg_window_loss={avg:.4f}"
            )

        if args.eval_every > 0 and step % args.eval_every == 0:
            eval_random_loss, eval_random_ppl = evaluate_random_windows(
                model, val_tokens, args.batch_size, args.seq_len, device, args.eval_steps
            )
            if args.eval_stateful:
                eval_stateful_loss, eval_stateful_ppl = evaluate_contiguous_streams(
                    model,
                    val_tokens,
                    args.batch_size,
                    args.seq_len,
                    device,
                    args.eval_steps,
                    seed=args.seed + 10_000 + step,
                    stream_advance=actual_stream_advance,
                    use_recurrent_state=use_recurrent_state,
                    has_deq=has_deq,
                    deq_warm_mode=effective_deq_warm_mode,
                    warm_shift=effective_warm_shift,
                )
                print(
                    f"eval step={step} eval_random_loss={eval_random_loss:.4f} eval_random_ppl={eval_random_ppl:.2f} "
                    f"eval_stateful_loss={eval_stateful_loss:.4f} eval_stateful_ppl={eval_stateful_ppl:.2f} "
                    f"eval_stateful_mamba_recurrent={int(use_recurrent_state)} "
                    f"eval_stateful_deq_warm_mode={effective_deq_warm_mode} "
                    f"eval_stateful_warm_shift={effective_warm_shift}"
                )
            else:
                print(f"eval step={step} eval_random_loss={eval_random_loss:.4f} eval_random_ppl={eval_random_ppl:.2f}")

        if args.generate_every > 0 and step % args.generate_every == 0:
            prompt_tokens = torch.tensor(list(args.prompt.encode("utf-8")), dtype=torch.long)
            out_tokens = generate(
                model,
                prompt_tokens,
                args.generate_len,
                device,
                args.seq_len,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None,
            )
            text = bytes(out_tokens.tolist()).decode("utf-8", errors="replace")
            print(f"generate step={step} prompt={args.prompt!r}\n{text}")

        if args.save_every > 0 and step % args.save_every == 0:
            path = save_checkpoint(model, opt, cfg, args, step)
            print(f"checkpoint step={step} path={path}")


if __name__ == "__main__":
    main()
