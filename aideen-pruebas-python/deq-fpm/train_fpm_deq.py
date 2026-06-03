from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchdeq import get_deq
except Exception:
    get_deq = None


# ============================================================
# Data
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


# ============================================================
# Model
# ============================================================

@dataclass
class FPMDEQConfig:
    vocab_size: int = 256
    d_model: int = 64

    deq_iters: int = 8
    deq_tol: float = 1.0e-4
    deq_beta: float = 0.5
    deq_f_solver: str = "fixed_point_iter"
    deq_b_solver: str = "fixed_point_iter"

    conv_kernel_size: int = 5

    fpm_slots: int = 8
    fpm_decay: float = 0.97
    fpm_write_rate: float = 0.15
    fpm_read_scale: float = 1.0
    fpm_write_from: str = "z_star"  # "z_star" or "delta"


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1.0e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * x / rms


class CausalDepthwiseConv1d(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.kernel_size = max(1, kernel_size)
        self.dilation = max(1, dilation)

        self.conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            groups=d_model,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        conv_in = x.transpose(1, 2)
        pad = (self.kernel_size - 1) * self.dilation
        conv_in = F.pad(conv_in, (pad, 0))
        return self.conv(conv_in).transpose(1, 2)


class FPMBlock(nn.Module):
    """
    FPM = memoria externa por fila de batch.

    memory: [B, S, D]
    x_b:    [B, T, D]

    Read:
        cada token consulta los slots de memoria con atención simple.

    Write:
        se resume z_star o delta a S slots y se mezcla con decay.
    """

    def __init__(self, cfg: FPMDEQConfig):
        super().__init__()
        self.cfg = cfg

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.write_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.write_gate = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.Sigmoid(),
        )

    def initial_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.cfg.fpm_slots,
            self.cfg.d_model,
            device=device,
            dtype=dtype,
        )

    def read(
        self,
        x_b: torch.Tensor,
        memory: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if memory is None:
            memory = self.initial_state(x_b.shape[0], x_b.device, x_b.dtype)

        q = self.q_proj(x_b)          # [B, T, D]
        k = self.k_proj(memory)       # [B, S, D]
        v = self.v_proj(memory)       # [B, S, D]

        scale = x_b.shape[-1] ** -0.5
        att = torch.softmax(torch.matmul(q, k.transpose(1, 2)) * scale, dim=-1)
        read = torch.matmul(att, v)
        read = self.out_proj(read) * self.cfg.fpm_read_scale

        return read, memory

    @torch.no_grad()
    def write(
        self,
        memory: torch.Tensor,
        x_b: torch.Tensor,
        z_star: torch.Tensor,
        z0: torch.Tensor,
    ) -> torch.Tensor:
        if self.cfg.fpm_write_from == "delta":
            source = z_star - z0
        else:
            source = z_star

        source = self.write_proj(source)

        b, t, d = source.shape
        s = self.cfg.fpm_slots

        if t >= s:
            chunks = torch.chunk(source, s, dim=1)
            write_values = torch.stack([c.mean(dim=1) for c in chunks], dim=1)
        else:
            write_values = torch.zeros_like(memory)
            write_values[:, :t, :] = source

        global_x = x_b.mean(dim=1, keepdim=True).expand_as(memory)
        gate = self.write_gate(torch.cat([memory, global_x], dim=-1))

        updated = (
            self.cfg.fpm_decay * memory
            + self.cfg.fpm_write_rate * gate * write_values
        )

        return updated.detach()


class FPMDEQCore(nn.Module):
    """
    DEQ operator:

        z_next = f(z, x, fpm_read)

    La FPM no es otra capa aparte.
    La FPM entra como condición del punto fijo.
    """

    def __init__(self, cfg: FPMDEQConfig):
        super().__init__()
        self.cfg = cfg

        self.norm_z = RMSNorm(cfg.d_model)
        self.norm_x = RMSNorm(cfg.d_model)
        self.norm_m = RMSNorm(cfg.d_model)
        self.out_norm = RMSNorm(cfg.d_model)

        self.z_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.x_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.m_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        k = cfg.conv_kernel_size
        self.z_conv1 = CausalDepthwiseConv1d(cfg.d_model, kernel_size=k, dilation=1)
        self.z_conv2 = CausalDepthwiseConv1d(cfg.d_model, kernel_size=k, dilation=2)
        self.z_conv3 = CausalDepthwiseConv1d(cfg.d_model, kernel_size=k, dilation=4)

        self.x_conv1 = CausalDepthwiseConv1d(cfg.d_model, kernel_size=k, dilation=1)
        self.x_conv2 = CausalDepthwiseConv1d(cfg.d_model, kernel_size=k, dilation=2)
        self.x_conv3 = CausalDepthwiseConv1d(cfg.d_model, kernel_size=k, dilation=4)

        self.z_temporal_mix = nn.Linear(cfg.d_model * 3, cfg.d_model, bias=False)
        self.x_temporal_mix = nn.Linear(cfg.d_model * 3, cfg.d_model, bias=False)

        self.gate = nn.Sequential(
            nn.Linear(cfg.d_model * 3, cfg.d_model),
            nn.Sigmoid(),
        )

        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.SiLU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
        )

        self.out_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        z: torch.Tensor,
        x_b: torch.Tensor,
        fpm_read: torch.Tensor,
    ) -> torch.Tensor:
        zn = self.norm_z(z)
        xn = self.norm_x(x_b)
        mn = self.norm_m(fpm_read)

        z_local = self.z_temporal_mix(
            torch.cat(
                [
                    self.z_conv1(zn),
                    self.z_conv2(zn),
                    self.z_conv3(zn),
                ],
                dim=-1,
            )
        )

        x_local = self.x_temporal_mix(
            torch.cat(
                [
                    self.x_conv1(xn),
                    self.x_conv2(xn),
                    self.x_conv3(xn),
                ],
                dim=-1,
            )
        )

        base = (
            self.z_proj(zn)
            + self.x_proj(xn)
            + self.m_proj(mn)
            + z_local
            + x_local
        )

        gate = self.gate(torch.cat([zn, xn, mn], dim=-1))
        delta = torch.tanh(self.mlp(base))
        candidate = self.out_norm(base + gate * self.out_scale * delta)

        return (1.0 - self.cfg.deq_beta) * z + self.cfg.deq_beta * candidate


class FPMDEQModel(nn.Module):
    def __init__(self, cfg: FPMDEQConfig):
        super().__init__()
        self.cfg = cfg

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.fpm = FPMBlock(cfg)
        self.deq_core = FPMDEQCore(cfg)

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if get_deq is not None:
            self.deq = get_deq(
                f_solver=cfg.deq_f_solver,
                f_max_iter=cfg.deq_iters,
                f_tol=cfg.deq_tol,
                b_solver=cfg.deq_b_solver,
                b_max_iter=cfg.deq_iters,
                b_tol=cfg.deq_tol,
            )
        else:
            self.deq = None

    def deq_solve(
        self,
        x_b: torch.Tensor,
        fpm_read: torch.Tensor,
        fpm_state: Optional[torch.Tensor],
        z_prev: Optional[torch.Tensor],
        deq_warm_mode: str,
        warm_shift: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        z0 = build_deq_warm_start(
            x_b,
            z_prev,
            fpm_state=fpm_state,
            mode=deq_warm_mode,
            shift=warm_shift,
        )

        def fixed_point_fn(z: torch.Tensor) -> torch.Tensor:
            return self.deq_core(z, x_b, fpm_read)

        if self.deq is not None:
            z_out, info = self.deq(
                fixed_point_fn,
                z0,
                solver_kwargs={
                    "f_max_iter": self.cfg.deq_iters,
                    "f_tol": self.cfg.deq_tol,
                },
            )

            if isinstance(z_out, (list, tuple)):
                z_star = z_out[-1]
            else:
                z_star = z_out

        else:
            z = z0
            abs_lowest = float("inf")
            rel_lowest = float("inf")

            for _ in range(self.cfg.deq_iters):
                z_next = fixed_point_fn(z)
                diff = z_next - z

                abs_err = diff.pow(2).mean().sqrt()
                rel_err = abs_err / z_next.pow(2).mean().sqrt().clamp_min(1.0e-6)

                abs_lowest = min(abs_lowest, float(abs_err.detach().cpu()))
                rel_lowest = min(rel_lowest, float(rel_err.detach().cpu()))

                z = z_next

            z_star = z
            info = {
                "abs_lowest": abs_lowest,
                "rel_lowest": rel_lowest,
                "nstep": self.cfg.deq_iters,
            }

        return z_star, z0, info

    def forward(
        self,
        tokens_b: torch.Tensor,
        *,
        fpm_state: Optional[torch.Tensor] = None,
        z_prev: Optional[torch.Tensor] = None,
        use_fpm: bool = True,
        fpm_write: bool = True,
        deq_warm_mode: str = "none",
        warm_shift: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        x_b = self.embed(tokens_b)

        if use_fpm:
            fpm_read, fpm_state = self.fpm.read(x_b, fpm_state)
        else:
            if fpm_state is None:
                fpm_state = self.fpm.initial_state(
                    x_b.shape[0],
                    x_b.device,
                    x_b.dtype,
                )
            fpm_read = torch.zeros_like(x_b)

        z_star, z0, deq_info = self.deq_solve(
            x_b=x_b,
            fpm_read=fpm_read,
            fpm_state=fpm_state,
            z_prev=z_prev,
            deq_warm_mode=deq_warm_mode,
            warm_shift=warm_shift,
        )

        logits = self.lm_head(self.final_norm(z_star))

        if use_fpm and fpm_write:
            fpm_state_next = self.fpm.write(
                memory=fpm_state,
                x_b=x_b,
                z_star=z_star,
                z0=z0,
            )
        else:
            fpm_state_next = fpm_state.detach()

        with torch.no_grad():
            f_z = self.deq_core(z_star, x_b, fpm_read)
            residual = f_z - z_star

        stats = {
            "deq_abs_lowest": to_float(deq_info.get("abs_lowest")),
            "deq_rel_lowest": to_float(deq_info.get("rel_lowest")),
            "deq_nstep": to_float(deq_info.get("nstep")),
            "deq_residual_rms": float(residual.pow(2).mean().sqrt().detach().cpu()),
            "z0_rms": rms_float(z0),
            "z_star_rms": rms_float(z_star),
            "x_rms": rms_float(x_b),
            "fpm_read_rms": rms_float(fpm_read),
            "fpm_state_rms": rms_float(fpm_state_next),
            "head_input_rms": rms_float(z_star),
        }

        return logits, fpm_state_next, z_star, stats


# ============================================================
# State helpers
# ============================================================

def build_deq_warm_start(
    x_b: torch.Tensor,
    z_prev: Optional[torch.Tensor],
    *,
    fpm_state: Optional[torch.Tensor] = None,
    mode: str,
    shift: int = 1,
) -> torch.Tensor:
    if mode == "none":
        return torch.zeros_like(x_b)

    if mode == "previous_z":
        if z_prev is None or z_prev.shape != x_b.shape:
            return torch.zeros_like(x_b)
        return z_prev

    if mode == "shifted":
        if z_prev is None or z_prev.shape != x_b.shape:
            return torch.zeros_like(x_b)

        if shift <= 0 or shift >= x_b.shape[1]:
            return torch.zeros_like(x_b)

        z0 = torch.zeros_like(x_b)
        z0[:, :-shift, :] = z_prev[:, shift:, :]
        return z0

    if mode == "fpm":
        if fpm_state is None:
            return torch.zeros_like(x_b)

    # fpm_state: [B, S, D]

    # x_b:       [B, T, D]

    #

    # La memoria FPM entra al DEQ como z0,

    # pero suave, para no dominar el punto fijo.

    pooled = fpm_state.mean(dim=1, keepdim=True)  # [B, 1, D]

    pooled = 0.25 * pooled

    return pooled.expand_as(x_b).contiguous()

    raise ValueError(f"unknown deq_warm_mode={mode}")


def detach_deq_state(z_star: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if z_star is None:
        return None
    return z_star.detach()


def reset_deq_state_rows(
    z_state: Optional[torch.Tensor],
    reset_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if z_state is None:
        return None
    if reset_mask is None or not bool(reset_mask.any()):
        return z_state

    mask = reset_mask.to(device=z_state.device, dtype=torch.bool)
    z_state = z_state.clone()
    z_state[mask] = 0
    return z_state


def detach_fpm_state(memory: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if memory is None:
        return None
    return memory.detach()


def reset_fpm_state_rows(
    memory: Optional[torch.Tensor],
    reset_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if memory is None:
        return None
    if reset_mask is None or not bool(reset_mask.any()):
        return memory

    mask = reset_mask.to(device=memory.device, dtype=torch.bool)
    memory = memory.clone()
    memory[mask] = 0
    return memory


def rms_float(x: torch.Tensor) -> float:
    return float(x.detach().pow(2).mean().sqrt().cpu())


def to_float(value) -> float:
    if value is None:
        return float("nan")
    if torch.is_tensor(value):
        return float(value.detach().float().mean().cpu())
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def parameter_counts(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================
# Eval / generation
# ============================================================

@torch.no_grad()
def evaluate_random_windows(
    model: FPMDEQModel,
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    steps: int,
    *,
    use_fpm: bool,
) -> Tuple[float, float]:
    was_training = model.training
    model.eval()

    total = 0.0

    for _ in range(steps):
        x, y = make_random_batch(tokens, batch_size, seq_len, device)

        logits, _, _, _ = model(
            x,
            fpm_state=None,
            z_prev=None,
            use_fpm=use_fpm,
            fpm_write=False,
            deq_warm_mode="none",
        )

        loss = F.cross_entropy(
            logits.view(-1, model.cfg.vocab_size),
            y.reshape(-1),
        )

        total += float(loss.cpu())

    if was_training:
        model.train()

    avg = total / max(1, steps)
    ppl = float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))
    return avg, ppl


@torch.no_grad()
def evaluate_contiguous_streams(
    model: FPMDEQModel,
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    steps: int,
    seed: int,
    stream_advance: int,
    *,
    use_fpm: bool,
    fpm_write: bool,
    deq_warm_mode: str,
    warm_shift: int,
) -> Tuple[float, float]:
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

    fpm_state = None
    deq_state = None
    total = 0.0

    for _ in range(steps):
        x, y, reset_mask = batcher.next()

        fpm_state = reset_fpm_state_rows(fpm_state, reset_mask)
        deq_state = reset_deq_state_rows(deq_state, reset_mask)

        logits, fpm_state, z_star, _ = model(
            x,
            fpm_state=fpm_state,
            z_prev=deq_state,
            use_fpm=use_fpm,
            fpm_write=fpm_write,
            deq_warm_mode=deq_warm_mode,
            warm_shift=warm_shift,
        )

        loss = F.cross_entropy(
            logits.view(-1, model.cfg.vocab_size),
            y.reshape(-1),
        )

        total += float(loss.cpu())

        fpm_state = detach_fpm_state(fpm_state)
        deq_state = detach_deq_state(z_star) if deq_warm_mode != "none" else None

    if was_training:
        model.train()

    avg = total / max(1, steps)
    ppl = float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))
    return avg, ppl


@torch.no_grad()
def generate(
    model: FPMDEQModel,
    prompt: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    context_len: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    *,
    use_fpm: bool = True,
) -> torch.Tensor:
    was_training = model.training
    model.eval()

    generated = [int(v) for v in prompt.tolist()]

    fpm_state = None
    deq_state = None

    for _ in range(max_new_tokens):
        context = torch.tensor(
            generated[-max(1, context_len):],
            dtype=torch.long,
            device=device,
        ).view(1, -1)

        logits, fpm_state, z_star, _ = model(
            context,
            fpm_state=fpm_state,
            z_prev=deq_state,
            use_fpm=use_fpm,
            fpm_write=True,
            deq_warm_mode="none",
        )

        fpm_state = detach_fpm_state(fpm_state)
        deq_state = None

        next_logits = logits[:, -1, :] / max(temperature, 1.0e-6)

        if top_k is not None and top_k > 0:
            vals, idx = torch.topk(
                next_logits,
                k=min(top_k, next_logits.shape[-1]),
                dim=-1,
            )
            filtered = torch.full_like(next_logits, float("-inf"))
            filtered.scatter_(dim=-1, index=idx, src=vals)
            next_logits = filtered

        probs = torch.softmax(next_logits, dim=-1)
        next_token = int(torch.multinomial(probs, num_samples=1).item())
        generated.append(next_token)

    if was_training:
        model.train()

    return torch.tensor(generated, dtype=torch.long)


def save_checkpoint(
    model: FPMDEQModel,
    opt: torch.optim.Optimizer,
    cfg: FPMDEQConfig,
    args,
    step: int,
    best_val: Optional[float] = None,
) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = "best" if best_val is not None else f"step{step}"
    path = out_dir / f"fpm_deq_{suffix}.pt"

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": asdict(cfg),
            "step": step,
            "best_val": best_val,
            "args": vars(args),
        },
        path,
    )

    return path


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="AIDEEN minimal FPM + DEQ trainer")

    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")

    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stream-advance", type=int, default=0)
    parser.add_argument("--batch-mode", choices=("random", "contiguous"), default="random")

    parser.add_argument("--d-model", type=int, default=64)

    parser.add_argument("--deq-iters", type=int, default=8)
    parser.add_argument("--deq-tol", type=float, default=1.0e-4)
    parser.add_argument("--deq-beta", type=float, default=0.5)
    parser.add_argument("--deq-f-solver", default="fixed_point_iter")
    parser.add_argument("--deq-b-solver", default="fixed_point_iter")

    parser.add_argument("--conv-kernel-size", type=int, default=5)

    parser.add_argument("--use-fpm", action="store_true", default=True)
    parser.add_argument("--no-fpm", action="store_false", dest="use_fpm")
    parser.add_argument("--fpm-write", action="store_true", default=True)
    parser.add_argument("--no-fpm-write", action="store_false", dest="fpm_write")

    parser.add_argument("--fpm-slots", type=int, default=8)
    parser.add_argument("--fpm-decay", type=float, default=0.97)
    parser.add_argument("--fpm-write-rate", type=float, default=0.15)
    parser.add_argument("--fpm-read-scale", type=float, default=1.0)
    parser.add_argument("--fpm-write-from", choices=("z_star", "delta"), default="z_star")

    parser.add_argument(
        "--deq-warm-mode",
        choices=("none", "previous_z", "shifted", "fpm"),
        default="none",
    )
    parser.add_argument("--warm-shift", type=int, default=1)

    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument("--eval-stateful", action="store_true")

    parser.add_argument("--generate-every", type=int, default=0)
    parser.add_argument("--generate-len", type=int, default=200)
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)

    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/fpm_deq"))

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    requested_device = choose_device(args.device)

    all_tokens = load_byte_tokens(args.corpus)
    train_tokens, val_tokens = split_train_val(all_tokens, args.val_frac)

    actual_stream_advance = args.seq_len if args.stream_advance <= 0 else args.stream_advance

    cfg = FPMDEQConfig(
        vocab_size=256,
        d_model=args.d_model,
        deq_iters=args.deq_iters,
        deq_tol=args.deq_tol,
        deq_beta=args.deq_beta,
        deq_f_solver=args.deq_f_solver,
        deq_b_solver=args.deq_b_solver,
        conv_kernel_size=args.conv_kernel_size,
        fpm_slots=args.fpm_slots,
        fpm_decay=args.fpm_decay,
        fpm_write_rate=args.fpm_write_rate,
        fpm_read_scale=args.fpm_read_scale,
        fpm_write_from=args.fpm_write_from,
    )

    model = FPMDEQModel(cfg).to(requested_device)
    device = requested_device

    with torch.no_grad():
        probe = torch.zeros(1, 1, dtype=torch.long, device=device)
        model(probe, use_fpm=args.use_fpm, fpm_write=False)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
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
            stream_advance=actual_stream_advance,
        )

    print(
        "fpm_deq_train "
        f"corpus={args.corpus} tokens={all_tokens.numel()} "
        f"train_tokens={train_tokens.numel()} val_tokens={val_tokens.numel()} "
        f"device={device} params_total={params_total} params_trainable={params_trainable} "
        f"batch={args.batch_size} seq_len={args.seq_len} batch_mode={args.batch_mode} "
        f"stream_advance={actual_stream_advance} d_model={args.d_model} "
        f"deq_iters={args.deq_iters} deq_beta={args.deq_beta} deq_tol={args.deq_tol} "
        f"torchdeq={int(get_deq is not None)} "
        f"use_fpm={int(args.use_fpm)} fpm_write={int(args.fpm_write)} "
        f"fpm_slots={args.fpm_slots} fpm_decay={args.fpm_decay} "
        f"fpm_write_rate={args.fpm_write_rate} fpm_read_scale={args.fpm_read_scale} "
        f"fpm_write_from={args.fpm_write_from} "
        f"deq_warm_mode={args.deq_warm_mode} warm_shift={args.warm_shift}"
    )

    print(
        "flow: tokens -> embed -> fpm_read(memory) -> "
        "z*=DEQ(lambda z: core(z, embed, fpm_read)) -> logits -> "
        "fpm_write(memory, z*)"
    )

    running = 0.0
    running_count = 0
    last_log_time = time.perf_counter()

    fpm_state = None
    deq_state = None
    best_val = None

    for step in range(1, args.steps + 1):
        if args.batch_mode == "random":
            x, y = make_random_batch(
                train_tokens,
                args.batch_size,
                args.seq_len,
                device,
            )

            fpm_state = None
            deq_state = None
            reset_rate = 1.0

        else:
            assert stream_batcher is not None
            x, y, reset_mask = stream_batcher.next()

            reset_rate = float(reset_mask.float().mean().cpu())

            fpm_state = reset_fpm_state_rows(fpm_state, reset_mask)
            deq_state = reset_deq_state_rows(deq_state, reset_mask)

        logits, fpm_state, z_star, stats = model(
            x,
            fpm_state=fpm_state,
            z_prev=deq_state,
            use_fpm=args.use_fpm,
            fpm_write=args.fpm_write,
            deq_warm_mode=args.deq_warm_mode,
            warm_shift=args.warm_shift,
        )

        loss = F.cross_entropy(
            logits.view(-1, cfg.vocab_size),
            y.reshape(-1),
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        opt.step()

        fpm_state = detach_fpm_state(fpm_state) if args.batch_mode == "contiguous" else None

        deq_state = (
            detach_deq_state(z_star)
            if args.batch_mode == "contiguous" and args.deq_warm_mode != "none"
            else None
        )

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

            print(
                f"step={step} "
                f"loss={loss.item():.4f} ppl_proxy={ppl:.2f} "
                f"avg_window_loss={avg:.4f} "
                f"deq_abs={stats['deq_abs_lowest']:.6f} "
                f"deq_rel={stats['deq_rel_lowest']:.6f} "
                f"deq_nstep={stats['deq_nstep']:.1f} "
                f"deq_residual={stats['deq_residual_rms']:.6f} "
                f"z0_rms={stats['z0_rms']:.6f} "
                f"z_star_rms={stats['z_star_rms']:.6f} "
                f"x_rms={stats['x_rms']:.6f} "
                f"fpm_read_rms={stats['fpm_read_rms']:.6f} "
                f"fpm_state_rms={stats['fpm_state_rms']:.6f} "
                f"reset_rate={reset_rate:.3f} "
                f"tok_per_sec={tok_per_sec:.1f}"
            )

        if args.eval_every > 0 and step % args.eval_every == 0:
            eval_loss, eval_ppl = evaluate_random_windows(
                model,
                val_tokens,
                args.batch_size,
                args.seq_len,
                device,
                args.eval_steps,
                use_fpm=args.use_fpm,
            )

            print(
                f"eval step={step} "
                f"eval_random_loss={eval_loss:.4f} "
                f"eval_random_ppl={eval_ppl:.2f}"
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
                    use_fpm=args.use_fpm,
                    fpm_write=args.fpm_write,
                    deq_warm_mode=args.deq_warm_mode,
                    warm_shift=args.warm_shift,
                )

                print(
                    f"eval_stateful step={step} "
                    f"loss={eval_stateful_loss:.4f} "
                    f"ppl={eval_stateful_ppl:.2f} "
                    f"use_fpm={int(args.use_fpm)} "
                    f"fpm_write={int(args.fpm_write)} "
                    f"deq_warm_mode={args.deq_warm_mode}"
                )

            if args.save_best:
                if best_val is None or eval_loss < best_val:
                    best_val = eval_loss
                    path = save_checkpoint(model, opt, cfg, args, step, best_val=best_val)
                    print(f"best_checkpoint step={step} val_loss={best_val:.4f} path={path}")

        if args.generate_every > 0 and step % args.generate_every == 0:
            prompt_tokens = torch.tensor(
                list(args.prompt.encode("utf-8")),
                dtype=torch.long,
            )

            out_tokens = generate(
                model,
                prompt_tokens,
                args.generate_len,
                device,
                args.seq_len,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None,
                use_fpm=args.use_fpm,
            )

            text = bytes(out_tokens.tolist()).decode("utf-8", errors="replace")
            print(f"generate step={step} prompt={args.prompt!r}\n{text}")

        if args.save_every > 0 and step % args.save_every == 0:
            path = save_checkpoint(model, opt, cfg, args, step)
            print(f"checkpoint step={step} path={path}")


if __name__ == "__main__":
    main()