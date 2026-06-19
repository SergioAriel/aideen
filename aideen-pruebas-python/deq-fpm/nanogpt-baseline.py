from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Data / Device
# ============================================================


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
        random_start = int(
            torch.randint(
                0,
                self.max_start + 1,
                (1,),
                generator=self.generator,
            )
        )
        stride = max(1, self.max_start // self.batch_size)
        return (random_start + row * stride) % (self.max_start + 1)

    def next(self) -> Tuple[torch.Tensor, torch.Tensor]:
        rows_x = []
        rows_y = []
        local = torch.arange(self.seq_len)
        for b in range(self.batch_size):
            cursor = int(self.cursors[b])
            if cursor + self.seq_len >= self.token_count - 1:
                cursor = self._sample_start(b)
                self.cursors[b] = cursor
            idx_x = cursor + local
            idx_y = cursor + local + 1
            rows_x.append(self.tokens[idx_x])
            rows_y.append(self.tokens[idx_y])
            self.cursors[b] += self.stream_advance
        return torch.stack(rows_x).to(self.device), torch.stack(rows_y).to(self.device)


# ============================================================
# Model
# ============================================================


@dataclass
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.0
    bias: bool = False


class LayerNorm(nn.Module):
    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1.0e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.d_model % cfg.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = cfg.n_head
        self.d_model = cfg.d_model
        self.head_dim = cfg.d_model // cfg.n_head
        self.c_attn = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.flash = hasattr(F, "scaled_dot_product_attention")
        if not self.flash:
            mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(
                1,
                1,
                cfg.block_size,
                cfg.block_size,
            )
            self.register_buffer("bias", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.size()
        q, k, v = self.c_attn(x).split(self.d_model, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        if self.flash:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :t, :t] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=cfg.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(cfg.d_model, cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = LayerNorm(cfg.d_model, cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class NanoGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(cfg.vocab_size, cfg.d_model),
                wpe=nn.Embedding(cfg.block_size, cfg.d_model),
                drop=nn.Dropout(cfg.dropout),
                h=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
                ln_f=LayerNorm(cfg.d_model, cfg.bias),
            )
        )
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.size()
        if t > self.cfg.block_size:
            raise ValueError(f"sequence length {t} > block_size {self.cfg.block_size}")
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        return self.lm_head(x)


# ============================================================
# Metrics / Eval
# ============================================================


@torch.no_grad()
def next_token_prediction_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    target_logits = flat_logits.gather(1, flat_targets[:, None]).squeeze(1)
    topk = torch.topk(flat_logits, k=min(10, flat_logits.shape[-1]), dim=-1).indices
    target_in_top = topk.eq(flat_targets[:, None])
    target_prob = torch.softmax(flat_logits, dim=-1).gather(
        1,
        flat_targets[:, None],
    ).squeeze(1)
    target_rank = (flat_logits > target_logits[:, None]).sum(dim=-1).float() + 1.0
    return {
        "top1": target_in_top[:, :1].any(dim=1).float().mean(),
        "top5": target_in_top[:, : min(5, topk.shape[1])].any(dim=1).float().mean(),
        "top10": target_in_top.any(dim=1).float().mean(),
        "target_prob": target_prob.mean(),
        "target_rank": target_rank.mean(),
    }


def add_metric_totals(totals: dict, metrics: dict) -> None:
    for key, value in metrics.items():
        totals[key] += value


@torch.no_grad()
def evaluate_random_windows(
    model: NanoGPT,
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    steps: int,
) -> Tuple[float, float, dict]:
    was_training = model.training
    model.eval()
    total = 0.0
    totals = {
        "top1": torch.tensor(0.0, device=device),
        "top5": torch.tensor(0.0, device=device),
        "top10": torch.tensor(0.0, device=device),
        "target_prob": torch.tensor(0.0, device=device),
        "target_rank": torch.tensor(0.0, device=device),
    }
    count = 0
    for _ in range(steps):
        x, y = make_random_batch(tokens, batch_size, seq_len, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, model.cfg.vocab_size), y.reshape(-1))
        total += float(loss.cpu())
        add_metric_totals(totals, next_token_prediction_metrics(logits, y))
        count += 1
    if was_training:
        model.train()
    avg = total / max(1, steps)
    ppl = float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))
    audit = {f"eval_random_{key}": float((value / max(1, count)).cpu()) for key, value in totals.items()}
    return avg, ppl, audit


@torch.no_grad()
def evaluate_contiguous_windows(
    model: NanoGPT,
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    steps: int,
    seed: int,
    stream_advance: int,
) -> Tuple[float, float, dict]:
    was_training = model.training
    model.eval()
    batcher = ContiguousStreamBatcher(
        tokens=tokens,
        batch_size=batch_size,
        seq_len=seq_len,
        device=device,
        seed=seed,
        stream_advance=stream_advance,
    )
    total = 0.0
    totals = {
        "top1": torch.tensor(0.0, device=device),
        "top5": torch.tensor(0.0, device=device),
        "top10": torch.tensor(0.0, device=device),
        "target_prob": torch.tensor(0.0, device=device),
        "target_rank": torch.tensor(0.0, device=device),
    }
    count = 0
    for _ in range(steps):
        x, y = batcher.next()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, model.cfg.vocab_size), y.reshape(-1))
        total += float(loss.cpu())
        add_metric_totals(totals, next_token_prediction_metrics(logits, y))
        count += 1
    if was_training:
        model.train()
    avg = total / max(1, steps)
    ppl = float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))
    audit = {f"eval_contiguous_{key}": float((value / max(1, count)).cpu()) for key, value in totals.items()}
    return avg, ppl, audit


def parameter_counts(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================
# Main
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Byte-level nanoGPT baseline for AIDEEN comparisons")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--stream-advance", type=int, default=0)
    parser.add_argument("--batch-mode", choices=("random", "contiguous"), default="contiguous")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument("--eval-contiguous", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    all_tokens = load_byte_tokens(args.corpus)
    train_tokens, val_tokens = split_train_val(all_tokens, args.val_frac)
    stream_advance = args.seq_len if args.stream_advance <= 0 else args.stream_advance

    cfg = GPTConfig(
        vocab_size=256,
        block_size=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_heads,
        d_model=args.d_model,
        dropout=args.dropout,
        bias=args.bias,
    )
    model = NanoGPT(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    params_total, params_trainable = parameter_counts(model)

    stream_batcher = None
    if args.batch_mode == "contiguous":
        stream_batcher = ContiguousStreamBatcher(
            train_tokens,
            args.batch_size,
            args.seq_len,
            device,
            seed=args.seed,
            stream_advance=stream_advance,
        )

    print(
        "nanogpt_train "
        f"corpus={args.corpus} tokens={all_tokens.numel()} "
        f"train_tokens={train_tokens.numel()} val_tokens={val_tokens.numel()} "
        f"device={device} params_total={params_total} params_trainable={params_trainable} "
        f"batch={args.batch_size} seq_len={args.seq_len} batch_mode={args.batch_mode} "
        f"stream_advance={stream_advance} d_model={args.d_model} "
        f"n_layer={args.n_layer} n_heads={args.n_heads} dropout={args.dropout} "
        f"lr={args.lr} weight_decay={args.weight_decay} seed={args.seed}"
    )

    running = 0.0
    running_count = 0
    last_log_time = time.perf_counter()

    for step in range(1, args.steps + 1):
        if args.batch_mode == "random":
            x, y = make_random_batch(train_tokens, args.batch_size, args.seq_len, device)
        else:
            assert stream_batcher is not None
            x, y = stream_batcher.next()

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.reshape(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        running += float(loss.detach().cpu())
        running_count += 1

        if step % args.log_every == 0 or step == 1:
            now = time.perf_counter()
            elapsed = max(1.0e-9, now - last_log_time)
            last_log_time = now
            tokens_processed = running_count * args.batch_size * args.seq_len
            tok_per_sec = tokens_processed / elapsed
            avg = running / max(1, running_count)
            running = 0.0
            running_count = 0
            ppl = torch.exp(loss.detach()).clamp(max=1.0e6).item()
            metrics = next_token_prediction_metrics(logits.detach(), y)
            print(
                f"step={step} "
                f"loss={loss.item():.4f} ppl_proxy={ppl:.2f} "
                f"avg_window_loss={avg:.4f} "
                f"top1={float(metrics['top1'].cpu()):.6f} "
                f"top5={float(metrics['top5'].cpu()):.6f} "
                f"top10={float(metrics['top10'].cpu()):.6f} "
                f"target_prob={float(metrics['target_prob'].cpu()):.6f} "
                f"target_rank={float(metrics['target_rank'].cpu()):.2f} "
                f"tok_per_sec={tok_per_sec:.1f}"
            )

        if args.eval_every > 0 and step % args.eval_every == 0:
            eval_loss, eval_ppl, audit = evaluate_random_windows(
                model,
                val_tokens,
                args.batch_size,
                args.seq_len,
                device,
                args.eval_steps,
            )
            print(
                f"eval step={step} "
                f"eval_random_loss={eval_loss:.4f} "
                f"eval_random_ppl={eval_ppl:.2f} "
                f"eval_random_top1={audit['eval_random_top1']:.6f} "
                f"eval_random_top5={audit['eval_random_top5']:.6f} "
                f"eval_random_top10={audit['eval_random_top10']:.6f} "
                f"eval_random_target_prob={audit['eval_random_target_prob']:.6f} "
                f"eval_random_target_rank={audit['eval_random_target_rank']:.2f}"
            )
            if args.eval_contiguous:
                cont_loss, cont_ppl, cont_audit = evaluate_contiguous_windows(
                    model,
                    val_tokens,
                    args.batch_size,
                    args.seq_len,
                    device,
                    args.eval_steps,
                    seed=args.seed + 10_000 + step,
                    stream_advance=stream_advance,
                )
                print(
                    f"eval_contiguous step={step} "
                    f"loss={cont_loss:.4f} "
                    f"ppl={cont_ppl:.2f} "
                    f"top1={cont_audit['eval_contiguous_top1']:.6f} "
                    f"top5={cont_audit['eval_contiguous_top5']:.6f} "
                    f"top10={cont_audit['eval_contiguous_top10']:.6f} "
                    f"target_prob={cont_audit['eval_contiguous_target_prob']:.6f} "
                    f"target_rank={cont_audit['eval_contiguous_target_rank']:.2f}"
                )


if __name__ == "__main__":
    main()
