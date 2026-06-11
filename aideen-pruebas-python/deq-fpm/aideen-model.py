from __future__ import annotations
import argparse
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    # pyrefly: ignore [missing-import]
    from torchdeq import get_deq as _get_deq
except Exception:
    _get_deq = None

get_deq: Any = _get_deq

AIDEEN_ARCHITECTURE_CONTRACT = (
    "AIDEEN path contract: "
    "embed -> DEQ(intra_block_comm + state_context_adapter) -> "
    "recurrent_readout -> lm_head, with state_writer exporting next state. "
    "--comm owns intra-block communication only; --state-backend owns "
    "post-DEQ recurrent readout and state writing."
)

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
class CleanDEQConfig:
    vocab_size: int = 256
    d_model: int = 64

    deq_iters: int = 8
    deq_tol: float = 1.0e-4
    deq_beta: float = 0.5
    deq_f_solver: str = "fixed_point_iter"
    deq_b_solver: str = "fixed_point_iter"
    comm: str = "identity"
    state_backend: str = "none"
    state_context_mode: str = "film"
    state_output_mode: str = "read_and_write"
    scan_impl: str = "loop"
    scan_chunk_size: int = 32
    n_heads: int = 4
    mlp_mult: int = 4
    selective_kv_dynamic_decay: bool = True
    selective_kv_write_gate: bool = True
    selective_kv_local_conv: bool = True
    selective_kv_decay_mode: str = "current"
    selective_kv_output_scale_init: float = -1.0
    selective_kv_decay_init: float = 2.0
    selective_kv_decay_min: float = 0.05
    selective_kv_decay_max: float = 0.98
    selective_kv_receptance_logit_scale: float = 1.0
    selective_kv_receptance_logit_bias: float = 0.0
    state_context_read_norm: str = "none"
    debug_finite_checks: bool = False


@dataclass
class SequenceState:
    kv_state: torch.Tensor
    k_state: torch.Tensor
    prev_zn: torch.Tensor


def state_tensor_to_b1d(
    x: torch.Tensor,
    *,
    batch: int,
    d_model: int,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    x = x.to(device=device, dtype=dtype)
    if x.dim() == 2:
        x = x[:, None, :]
    expected_shape = (batch, 1, d_model)
    if tuple(x.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape} or "
            f"{(batch, d_model)}, got {tuple(x.shape)}"
        )
    return x


def state_tensor_to_bd(
    x: torch.Tensor,
    *,
    batch: int,
    d_model: int,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return state_tensor_to_b1d(
        x,
        batch=batch,
        d_model=d_model,
        name=name,
        device=device,
        dtype=dtype,
    ).squeeze(1)


def tensor_mean_float(x: torch.Tensor) -> float:
    return float(x.detach().float().mean().cpu())


def tensor_min_float(x: torch.Tensor) -> float:
    return float(x.detach().float().min().cpu())


def tensor_max_float(x: torch.Tensor) -> float:
    return float(x.detach().float().max().cpu())


def tensor_std_float(x: torch.Tensor) -> float:
    return float(x.detach().float().std(unbiased=False).cpu())


def tensor_rms_float(x: torch.Tensor) -> float:
    return float(x.detach().float().pow(2).mean().sqrt().cpu())


def normalize_read_tensor(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return x
    if mode == "rms":
        denom = x.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-6)
        return x / denom
    raise ValueError(f"unknown read norm mode={mode}")


def assert_finite_tensor(name: str, x: torch.Tensor, enabled: bool = True) -> None:
    if enabled and not torch.isfinite(x).all():
        raise FloatingPointError(f"{name} contains NaN or Inf")


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1.0e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * x / rms


class IdentityTokenCommunication(nn.Module):
    def __init__(self, cfg):
        super().__init__()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z


class GatedMLPCommunication(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.SiLU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
        )
        self.gate = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        return z + self.gate(zn) * self.mlp(zn)


class CausalSelfAttentionCommunication(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model debe ser divisible por n_heads")

        self.norm = RMSNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, t, d = z.shape
        zn = self.norm(z)

        q = self.q_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
        )

        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return z + self.out_proj(out)


class LinearAttentionCommunication(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model debe ser divisible por n_heads")

        self.norm = RMSNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, t, d = z.shape
        zn = self.norm(z)

        q = self.q_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.feature_map(q)
        k = self.feature_map(k)

        kv = k.unsqueeze(-1) * v.unsqueeze(-2)
        kv_cumsum = kv.cumsum(dim=2)

        k_cumsum = k.cumsum(dim=2)

        numerator = (q.unsqueeze(-2) @ kv_cumsum).squeeze(-2)
        denominator = (q * k_cumsum).sum(dim=-1, keepdim=True).clamp_min(1.0e-6)

        out = numerator / denominator
        out = out.transpose(1, 2).contiguous().view(b, t, d)

        return z + self.out_proj(out)


class GatedLinearAttentionCommunication(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model debe ser divisible por n_heads")

        self.norm = RMSNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gate = nn.Linear(cfg.d_model, cfg.d_model)
        self.out_norm = RMSNorm(cfg.d_model)

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, t, d = z.shape
        zn = self.norm(z)

        q = self.q_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.feature_map(q)
        k = self.feature_map(k)

        kv = k.unsqueeze(-1) * v.unsqueeze(-2)
        kv_cumsum = kv.cumsum(dim=2)
        k_cumsum = k.cumsum(dim=2)

        numerator = (q.unsqueeze(-2) @ kv_cumsum).squeeze(-2)
        denominator = (q * k_cumsum).sum(dim=-1, keepdim=True).clamp_min(1.0e-6)

        out = numerator / denominator
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        out = self.out_proj(out)

        gate = torch.sigmoid(self.gate(zn))
        return self.out_norm(z + gate * out)


class ParallelRetentionCommunication(nn.Module):
    """
    Causal token communication with per-head exponential retention.

    This is intentionally local to the DEQ core: it lets each token read a
    decayed summary of previous tokens without adding an external memory path.
    """

    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model debe ser divisible por n_heads")

        self.norm = RMSNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_norm = RMSNorm(cfg.d_model)

        # One learned decay per head. The init gives moderately long retention
        # while sigmoid keeps the recurrence stable in (0, 1).
        self.decay_logit = nn.Parameter(torch.full((cfg.n_heads,), 2.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, t, d = z.shape
        zn = self.norm(z)

        q = self.q_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(zn).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        q = q / math.sqrt(self.head_dim)

        positions = torch.arange(t, device=z.device)
        distance = positions[:, None] - positions[None, :]
        causal = distance >= 0
        distance = distance.clamp_min(0).to(dtype=z.dtype)

        decay = torch.sigmoid(self.decay_logit).to(dtype=z.dtype)
        weights = decay[:, None, None].pow(distance[None, :, :])
        weights = weights.masked_fill(~causal[None, :, :], 0.0)

        # Retention-style causal linear read:
        # out[t] = q[t] @ sum_i<=t decay^(t-i) k[i] v[i]^T
        kv = torch.einsum("bhic,bhid->bhicd", k, v)
        retained_kv = torch.einsum("hti,bhicd->bhtcd", weights, kv)
        out = torch.einsum("bhtc,bhtcd->bhtd", q, retained_kv)

        # Normalize by retained key mass to keep scale comparable across T.
        key_mass = torch.einsum("hti,bhic->bhtc", weights, k.abs()).sum(
            dim=-1, keepdim=True
        )
        out = out / key_mass.clamp_min(1.0)

        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.out_norm(z + self.out_proj(out))


class RWKVTimeMixCommunication(nn.Module):
    """
    RWKV-style causal time mixing inside the DEQ state.

    The module mixes each token with its previous-token state, then uses a
    decayed key/value accumulator gated by a receptance signal. When state_in is
    provided, it is treated as a frozen prefix for the current block.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.norm = RMSNorm(d)
        self.time_mix_k = nn.Parameter(torch.linspace(0.0, 1.0, d).view(1, 1, d))
        self.time_mix_v = nn.Parameter(torch.linspace(1.0, 0.0, d).view(1, 1, d))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.receptance = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.decay_logit = nn.Parameter(torch.full((d,), 2.0))

    def _shift_right(
        self,
        x: torch.Tensor,
        prev_zn: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x_prev = torch.zeros_like(x)
        if prev_zn is not None:
            prev_zn = state_tensor_to_bd(
                prev_zn,
                batch=x.shape[0],
                d_model=x.shape[2],
                name="SequenceState.prev_zn",
                device=x.device,
                dtype=x.dtype,
            )
            x_prev[:, 0, :] = prev_zn
        if x.shape[1] > 1:
            x_prev[:, 1:, :] = x[:, :-1, :]
        return x_prev

    def forward_block(
        self,
        z: torch.Tensor,
        state_in: Optional[SequenceState] = None,
        return_state: bool = False,
    ):
        zn = self.norm(z)
        prev_zn = None
        if state_in is not None:
            prev_zn = state_in.prev_zn
        z_prev = self._shift_right(zn, prev_zn)

        xk = zn * self.time_mix_k + z_prev * (1.0 - self.time_mix_k)
        xv = zn * self.time_mix_v + z_prev * (1.0 - self.time_mix_v)
        xr = zn * self.time_mix_r + z_prev * (1.0 - self.time_mix_r)

        k = torch.exp(torch.clamp(self.key(xk), max=4.0))
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))
        decay = torch.sigmoid(self.decay_logit).to(dtype=z.dtype).view(1, -1)

        if state_in is None:
            num_state = torch.zeros(z.shape[0], z.shape[2], device=z.device, dtype=z.dtype)
            den_state = torch.zeros(z.shape[0], z.shape[2], device=z.device, dtype=z.dtype)
        else:
            num_state = state_tensor_to_bd(
                state_in.kv_state,
                batch=z.shape[0],
                d_model=z.shape[2],
                name="SequenceState.kv_state",
                device=z.device,
                dtype=z.dtype,
            )
            den_state = state_tensor_to_bd(
                state_in.k_state,
                batch=z.shape[0],
                d_model=z.shape[2],
                name="SequenceState.k_state",
                device=z.device,
                dtype=z.dtype,
            )

        outs = []
        for i in range(z.shape[1]):
            num_state = decay * num_state + k[:, i, :] * v[:, i, :]
            den_state = decay * den_state + k[:, i, :]
            outs.append(r[:, i, :] * num_state / den_state.abs().clamp_min(1.0e-6))

        out = torch.stack(outs, dim=1)
        z_comm = self.out_norm(z + self.out_proj(out))

        if return_state:
            state_out = SequenceState(
                kv_state=num_state[:, None, :],
                k_state=den_state[:, None, :],
                prev_zn=zn[:, -1:, :],
            )
            return z_comm, state_out

        return z_comm

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward_block(z, state_in=None, return_state=False)

class RWKVTokenMixCommunication(nn.Module):
    """
    RWKV-like communication-only token mixing.

    This keeps the static previous-token interpolation idea from RWKV, but
    removes the selective accumulator, receptance gate, and persistent state.
    Use this as an intra-DEQ communication baseline when external selectivity
    is handled by --state-backend.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.norm = RMSNorm(d)
        self.time_mix = nn.Parameter(torch.linspace(0.0, 1.0, d).view(1, 1, d))
        self.value = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.output_scale_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        z_prev = torch.zeros_like(zn)
        if zn.shape[1] > 1:
            z_prev[:, 1:, :] = zn[:, :-1, :]

        mixed = zn * self.time_mix + z_prev * (1.0 - self.time_mix)
        value = self.value(mixed)
        out = self.out_proj(value)
        scale = torch.sigmoid(self.output_scale_logit)
        z_comm = self.out_norm(z + scale * out)
        self.last_stats = {
            "rwkv_token_mix_value_rms": tensor_rms_float(value),
            "rwkv_token_mix_delta_rms": tensor_rms_float(scale * out),
            "rwkv_token_mix_output_scale": tensor_mean_float(scale),
        }
        return z_comm


def selective_scan_loop(
    a: torch.Tensor,
    u: torch.Tensor,
    gate: torch.Tensor,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if state is None:
        running_state = torch.zeros(
            a.shape[0],
            a.shape[2],
            device=a.device,
            dtype=a.dtype,
        )
    else:
        running_state = state.to(device=a.device, dtype=a.dtype)
        if running_state.dim() == 3 and running_state.shape[1] == 1:
            running_state = running_state.squeeze(1)
        expected_shape = (a.shape[0], a.shape[2])
        if tuple(running_state.shape) != expected_shape:
            raise ValueError(
                "selective scan state must have shape "
                f"{expected_shape}, got {tuple(running_state.shape)}"
            )

    outs = []
    for i in range(a.shape[1]):
        running_state = a[:, i, :] * running_state + u[:, i, :]
        outs.append(gate[:, i, :] * running_state)

    return torch.stack(outs, dim=1), running_state


def selective_scan_parallel_prefix(
    a: torch.Tensor,
    u: torch.Tensor,
    gate: torch.Tensor,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if state is None:
        initial_state = torch.zeros(
            a.shape[0],
            a.shape[2],
            device=a.device,
            dtype=a.dtype,
        )
    else:
        initial_state = state.to(device=a.device, dtype=a.dtype)
        if initial_state.dim() == 3 and initial_state.shape[1] == 1:
            initial_state = initial_state.squeeze(1)
        expected_shape = (a.shape[0], a.shape[2])
        if tuple(initial_state.shape) != expected_shape:
            raise ValueError(
                "selective scan state must have shape "
                f"{expected_shape}, got {tuple(initial_state.shape)}"
            )

    prefix = torch.cumprod(a, dim=1)
    # This is a validation baseline, not the production path. Use the dtype
    # floor rather than a large clamp so short-sequence equivalence with the
    # loop recurrence is preserved; long sequences may still be fragile.
    denom = prefix.clamp_min(torch.finfo(prefix.dtype).tiny)
    scan = torch.cumsum(u / denom, dim=1)
    state_seq = prefix * (initial_state[:, None, :] + scan)
    return gate * state_seq, state_seq[:, -1, :]


def selective_scan_chunked(
    a: torch.Tensor,
    u: torch.Tensor,
    gate: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    chunk_size = max(1, int(chunk_size))
    state_i = state
    outs = []
    for start in range(0, a.shape[1], chunk_size):
        end = min(start + chunk_size, a.shape[1])
        out_i, state_i = selective_scan_loop(
            a[:, start:end, :],
            u[:, start:end, :],
            gate[:, start:end, :],
            state=state_i,
        )
        outs.append(out_i)
    return torch.cat(outs, dim=1), state_i


def selective_kv_scan_loop(
    a: torch.Tensor,
    kv_write: torch.Tensor,
    k_write: torch.Tensor,
    state_kv: Optional[torch.Tensor] = None,
    state_k: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if state_kv is None:
        running_kv = torch.zeros(
            a.shape[0],
            a.shape[2],
            device=a.device,
            dtype=a.dtype,
        )
    else:
        running_kv = state_kv.to(device=a.device, dtype=a.dtype)
        if running_kv.dim() == 3 and running_kv.shape[1] == 1:
            running_kv = running_kv.squeeze(1)

    if state_k is None:
        running_k = torch.zeros(
            a.shape[0],
            a.shape[2],
            device=a.device,
            dtype=a.dtype,
        )
    else:
        running_k = state_k.to(device=a.device, dtype=a.dtype)
        if running_k.dim() == 3 and running_k.shape[1] == 1:
            running_k = running_k.squeeze(1)

    expected_shape = (a.shape[0], a.shape[2])
    if tuple(running_kv.shape) != expected_shape:
        raise ValueError(
            f"kv_state must have shape {expected_shape}, got {tuple(running_kv.shape)}"
        )
    if tuple(running_k.shape) != expected_shape:
        raise ValueError(
            f"k_state must have shape {expected_shape}, got {tuple(running_k.shape)}"
        )

    kv_outs = []
    k_outs = []
    for i in range(a.shape[1]):
        running_kv = a[:, i, :] * running_kv + kv_write[:, i, :]
        running_k = a[:, i, :] * running_k + k_write[:, i, :]
        kv_outs.append(running_kv)
        k_outs.append(running_k)

    return (
        torch.stack(kv_outs, dim=1),
        torch.stack(k_outs, dim=1),
        running_kv,
        running_k,
    )


def selective_kv_scan_chunked(
    a: torch.Tensor,
    kv_write: torch.Tensor,
    k_write: torch.Tensor,
    state_kv: Optional[torch.Tensor] = None,
    state_k: Optional[torch.Tensor] = None,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    chunk_size = max(1, int(chunk_size))
    kv_i = state_kv
    k_i = state_k
    kv_outs = []
    k_outs = []
    for start in range(0, a.shape[1], chunk_size):
        end = min(start + chunk_size, a.shape[1])
        kv_seq_i, k_seq_i, kv_i, k_i = selective_kv_scan_loop(
            a[:, start:end, :],
            kv_write[:, start:end, :],
            k_write[:, start:end, :],
            state_kv=kv_i,
            state_k=k_i,
        )
        kv_outs.append(kv_seq_i)
        k_outs.append(k_seq_i)
    return torch.cat(kv_outs, dim=1), torch.cat(k_outs, dim=1), kv_i, k_i


def run_selective_kv_scan(
    a: torch.Tensor,
    kv_write: torch.Tensor,
    k_write: torch.Tensor,
    state_kv: Optional[torch.Tensor],
    state_k: Optional[torch.Tensor],
    impl: str,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    a = a.clamp(1.0e-4, 0.999)
    if impl == "loop":
        return selective_kv_scan_loop(
            a,
            kv_write,
            k_write,
            state_kv=state_kv,
            state_k=state_k,
        )
    if impl == "chunked":
        return selective_kv_scan_chunked(
            a,
            kv_write,
            k_write,
            state_kv=state_kv,
            state_k=state_k,
            chunk_size=chunk_size,
        )
    if impl == "parallel_prefix":
        raise ValueError(
            "parallel_prefix is validation-only for KV state backends; "
            "use loop or chunked for train/eval runs."
        )
    raise ValueError(f"unknown scan_impl={impl}")


def run_selective_scan(
    a: torch.Tensor,
    u: torch.Tensor,
    gate: torch.Tensor,
    state: Optional[torch.Tensor],
    impl: str,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    a = a.clamp(1.0e-4, 0.999)
    if impl == "loop":
        return selective_scan_loop(a, u, gate, state=state)
    if impl == "parallel_prefix":
        return selective_scan_parallel_prefix(a, u, gate, state=state)
    if impl == "chunked":
        return selective_scan_chunked(
            a,
            u,
            gate,
            state=state,
            chunk_size=chunk_size,
        )
    raise ValueError(f"unknown scan_impl={impl}")


class SelectiveScanCommunication(nn.Module):
    """
    Minimal input-dependent diagonal selective scan.

    This approximates the useful invariant of selective SSMs for this probe:
    each token controls how much previous state to retain and how much new
    content to write, without adding attention or external memory.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.norm = RMSNorm(d)
        self.in_proj = nn.Linear(d, 4 * d)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.base_decay_logit = nn.Parameter(torch.full((d,), 2.0))
        self.scan_impl = cfg.scan_impl
        self.scan_chunk_size = cfg.scan_chunk_size

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        a_raw, b_raw, c_raw, gate_raw = self.in_proj(zn).chunk(4, dim=-1)

        base_decay = torch.sigmoid(self.base_decay_logit).to(dtype=z.dtype).view(1, 1, -1)
        a = torch.sigmoid(a_raw) * base_decay
        u = torch.sigmoid(b_raw) * torch.tanh(c_raw)
        gate = torch.sigmoid(gate_raw)

        out, _ = run_selective_scan(
            a,
            u,
            gate,
            state=None,
            impl=self.scan_impl,
            chunk_size=self.scan_chunk_size,
        )
        return self.out_norm(z + self.out_proj(out))


class ParallelScanCommunication(nn.Module):
    """
    Lightweight intra-DEQ causal token mixing.

    This module intentionally does not run a recurrent scan or own persistent
    memory. Persistent selective recurrence belongs to --state-backend.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.norm = RMSNorm(d)
        self.time_mix = nn.Parameter(torch.linspace(0.0, 1.0, d).view(1, 1, d))
        self.value = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.output_scale_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        z_prev = torch.zeros_like(zn)
        if zn.shape[1] > 1:
            z_prev[:, 1:, :] = zn[:, :-1, :]

        mixed = zn * self.time_mix + z_prev * (1.0 - self.time_mix)
        v = torch.tanh(self.value(mixed))
        g = torch.sigmoid(self.gate(zn))
        scale = torch.sigmoid(self.output_scale_logit)
        return self.out_norm(z + scale * self.out_proj(g * v))


class ParallelSelectiveScanCommunication(nn.Module):
    """
    Vectorized diagonal selective scan.

    It computes the same causal form as:
        state_t = a_t * state_{t-1} + u_t
    using prefix products, so communication remains causal without a Python
    loop over tokens.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.norm = RMSNorm(d)
        self.in_proj = nn.Linear(d, 4 * d)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.base_decay_logit = nn.Parameter(torch.full((d,), 2.0))
        self.scan_impl = "parallel_prefix"

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        a_raw, b_raw, c_raw, gate_raw = self.in_proj(zn).chunk(4, dim=-1)

        base_decay = torch.sigmoid(self.base_decay_logit).to(dtype=z.dtype).view(1, 1, -1)
        a = (torch.sigmoid(a_raw) * base_decay).clamp(1.0e-4, 0.999)
        u = torch.sigmoid(b_raw) * torch.tanh(c_raw)
        gate = torch.sigmoid(gate_raw)

        out, _ = selective_scan_parallel_prefix(a, u, gate, state=None)
        return self.out_norm(z + self.out_proj(out))


class StatefulSelectiveScanBackend(nn.Module):
    """
    Persistent selective KV-scan backend.

    This is the inter-block memory path for the parallel/selective route. It
    receives the output of --comm, reads frozen state inside the DEQ when a
    state is provided, and exports the next state only after z*.

    It is intentionally comparable to RWKVTimeMixCommunication:
    - kv_state stores weighted value memory.
    - k_state stores accumulated key/mass normalization.
    - prev_zn stores the previous normalized token for block-boundary mixing.
    - retention/write/read are produced as a selective scan policy.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.norm = RMSNorm(d)
        self.time_mix_k = nn.Parameter(torch.linspace(0.0, 1.0, d).view(1, 1, d))
        self.time_mix_v = nn.Parameter(torch.linspace(1.0, 0.0, d).view(1, 1, d))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.time_mix_a = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.receptance = nn.Linear(d, d, bias=False)
        self.decay_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.base_decay_logit = nn.Parameter(torch.full((d,), 2.0))
        self.scan_impl = cfg.scan_impl
        self.scan_chunk_size = cfg.scan_chunk_size

    def _shift_right(
        self,
        x: torch.Tensor,
        prev_zn: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x_prev = torch.zeros_like(x)
        if prev_zn is not None:
            prev_zn = state_tensor_to_bd(
                prev_zn,
                batch=x.shape[0],
                d_model=x.shape[2],
                name="state_backend selective_scan prev_zn",
                device=x.device,
                dtype=x.dtype,
            )
            x_prev[:, 0, :] = prev_zn
        if x.shape[1] > 1:
            x_prev[:, 1:, :] = x[:, :-1, :]
        return x_prev

    def forward_block(
        self,
        z: torch.Tensor,
        state_in: Optional[SequenceState] = None,
        return_state: bool = False,
    ):
        zn = self.norm(z)
        prev_zn = state_in.prev_zn if state_in is not None else None
        z_prev = self._shift_right(zn, prev_zn)

        xk = zn * self.time_mix_k + z_prev * (1.0 - self.time_mix_k)
        xv = zn * self.time_mix_v + z_prev * (1.0 - self.time_mix_v)
        xr = zn * self.time_mix_r + z_prev * (1.0 - self.time_mix_r)
        xa = zn * self.time_mix_a + z_prev * (1.0 - self.time_mix_a)

        k = torch.exp(torch.clamp(self.key(xk), max=4.0))
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))
        base_decay = torch.sigmoid(self.base_decay_logit).to(dtype=z.dtype).view(1, 1, -1)
        token_decay = torch.sigmoid(self.decay_proj(xa))
        a = base_decay * token_decay

        if state_in is None:
            kv_state = torch.zeros(z.shape[0], z.shape[2], device=z.device, dtype=z.dtype)
            k_state = torch.zeros(z.shape[0], z.shape[2], device=z.device, dtype=z.dtype)
        else:
            kv_state = state_tensor_to_bd(
                state_in.kv_state,
                batch=z.shape[0],
                d_model=z.shape[2],
                name="state_backend selective_scan kv_state",
                device=z.device,
                dtype=z.dtype,
            )
            k_state = state_tensor_to_bd(
                state_in.k_state,
                batch=z.shape[0],
                d_model=z.shape[2],
                name="state_backend selective_scan k_state",
                device=z.device,
                dtype=z.dtype,
            )

        kv_write = k * v
        k_write = k
        kv_seq, k_seq, kv_state, k_state = run_selective_kv_scan(
            a,
            kv_write,
            k_write,
            state_kv=kv_state,
            state_k=k_state,
            impl=self.scan_impl,
            chunk_size=self.scan_chunk_size,
        )
        out = r * kv_seq / k_seq.abs().clamp_min(1.0e-6)
        z_comm = self.out_norm(z + self.out_proj(out))

        if return_state:
            state_out = SequenceState(
                kv_state=kv_state[:, None, :],
                k_state=k_state[:, None, :],
                prev_zn=zn[:, -1:, :],
            )
            return z_comm, state_out

        return z_comm

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward_block(z, state_in=None, return_state=False)


class SelectiveKVStateBackend(nn.Module):
    """
    Persistent selective KV-scan backend.

    AIDEEN's explicit selective KV backend. It keeps the same state contract as
    StatefulSelectiveScanBackend, while exposing AIDEEN-specific ablations for
    dynamic decay, write mass, local convolution, decay init, and output scale.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.dynamic_decay = cfg.selective_kv_dynamic_decay
        self.write_gate = cfg.selective_kv_write_gate
        self.use_local_conv = cfg.selective_kv_local_conv
        self.decay_mode = cfg.selective_kv_decay_mode
        self.norm = RMSNorm(d)
        if self.use_local_conv:
            self.local_conv = nn.Conv1d(
                d,
                d,
                kernel_size=3,
                groups=d,
                bias=False,
            )
            nn.init.zeros_(self.local_conv.weight)
        self.time_mix_k = nn.Parameter(torch.linspace(0.0, 1.0, d).view(1, 1, d))
        self.time_mix_v = nn.Parameter(torch.linspace(1.0, 0.0, d).view(1, 1, d))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.time_mix_a = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.receptance = nn.Linear(d, d, bias=False)
        self.decay_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.base_decay_logit = nn.Parameter(torch.full((d,), cfg.selective_kv_decay_init))
        self.decay_min = float(cfg.selective_kv_decay_min)
        self.decay_max = float(cfg.selective_kv_decay_max)
        self.receptance_logit_scale = float(cfg.selective_kv_receptance_logit_scale)
        self.receptance_logit_bias = float(cfg.selective_kv_receptance_logit_bias)
        if not 0.0 <= self.decay_min < self.decay_max <= 1.0:
            raise ValueError(
                "AIDEEN decay range must satisfy "
                f"0 <= min < max <= 1, got min={self.decay_min} max={self.decay_max}"
            )
        if self.receptance_logit_scale <= 0.0:
            raise ValueError(
                "selective_kv_receptance_logit_scale must be positive, "
                f"got {self.receptance_logit_scale}"
            )
        if self.decay_mode == "logit_mod":
            nn.init.zeros_(self.decay_proj.weight)
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.selective_kv_output_scale_init))
        self.scan_impl = cfg.scan_impl
        self.scan_chunk_size = cfg.scan_chunk_size
        self.last_stats = {}

    def _shift_right(
        self,
        x: torch.Tensor,
        prev_zn: Optional[torch.Tensor],
    ) -> torch.Tensor:
        x_prev = torch.zeros_like(x)
        if prev_zn is not None:
            prev_zn = state_tensor_to_bd(
                prev_zn,
                batch=x.shape[0],
                d_model=x.shape[2],
                name="state_backend selective_scan prev_zn",
                device=x.device,
                dtype=x.dtype,
            )
            x_prev[:, 0, :] = prev_zn
        if x.shape[1] > 1:
            x_prev[:, 1:, :] = x[:, :-1, :]
        return x_prev

    def forward_block(
        self,
        z: torch.Tensor,
        state_in: Optional[SequenceState] = None,
        return_state: bool = False,
    ):
        zn = self.norm(z)
        if self.use_local_conv:
            conv_in = F.pad(zn.transpose(1, 2), (2, 0))
            zn = zn + self.local_conv(conv_in).transpose(1, 2)
        prev_zn = state_in.prev_zn if state_in is not None else None
        z_prev = self._shift_right(zn, prev_zn)

        xk = zn * self.time_mix_k + z_prev * (1.0 - self.time_mix_k)
        xv = zn * self.time_mix_v + z_prev * (1.0 - self.time_mix_v)
        xr = zn * self.time_mix_r + z_prev * (1.0 - self.time_mix_r)
        xa = zn * self.time_mix_a + z_prev * (1.0 - self.time_mix_a)

        if self.write_gate:
            k = F.softplus(self.key(xk))
        else:
            k = torch.ones_like(xk)
        v = self.value(xv)
        receptance_logits = (
            self.receptance(xr) * self.receptance_logit_scale
            + self.receptance_logit_bias
        )
        r = torch.sigmoid(receptance_logits)
        decay_logits = self.base_decay_logit.to(dtype=z.dtype).view(1, 1, -1)
        if self.decay_mode == "current":
            base_decay = torch.sigmoid(decay_logits)
            if self.dynamic_decay:
                token_decay = torch.sigmoid(self.decay_proj(xa))
            else:
                token_decay = torch.ones_like(xa)
            a = base_decay * token_decay
        elif self.decay_mode == "logit_mod":
            if self.dynamic_decay:
                decay_logits = decay_logits + self.decay_proj(xa)
            raw_decay = torch.sigmoid(decay_logits)
            a = self.decay_min + (self.decay_max - self.decay_min) * raw_decay
        else:
            raise ValueError(f"unknown selective_kv_decay_mode={self.decay_mode}")
        a = a.expand_as(k)

        if state_in is None:
            kv_state = torch.zeros(z.shape[0], z.shape[2], device=z.device, dtype=z.dtype)
            k_state = torch.zeros(z.shape[0], z.shape[2], device=z.device, dtype=z.dtype)
        else:
            kv_state = state_tensor_to_bd(
                state_in.kv_state,
                batch=z.shape[0],
                d_model=z.shape[2],
                name="state_backend selective_scan kv_state",
                device=z.device,
                dtype=z.dtype,
            )
            k_state = state_tensor_to_bd(
                state_in.k_state,
                batch=z.shape[0],
                d_model=z.shape[2],
                name="state_backend selective_scan k_state",
                device=z.device,
                dtype=z.dtype,
            )

        kv_write = k * v
        k_write = k
        kv_seq, k_seq, kv_state, k_state = run_selective_kv_scan(
            a,
            kv_write,
            k_write,
            state_kv=kv_state,
            state_k=k_state,
            impl=self.scan_impl,
            chunk_size=self.scan_chunk_size,
        )
        out = r * kv_seq / k_seq.abs().clamp_min(1.0e-6)
        scale = torch.sigmoid(self.output_scale_logit)
        z_comm = self.out_norm(z + scale * self.out_proj(out))
        self.last_stats = {
            "selective_kv_decay_mean": tensor_mean_float(a),
            "selective_kv_decay_min": tensor_min_float(a),
            "selective_kv_decay_max": tensor_max_float(a),
            "selective_kv_decay_std": tensor_std_float(a),
            "selective_kv_decay_low_frac": tensor_mean_float((a < 0.1).float()),
            "selective_kv_decay_high_frac": tensor_mean_float((a > 0.9).float()),
            "selective_kv_write_mean": tensor_mean_float(k),
            "selective_kv_write_std": tensor_std_float(k),
            "selective_kv_write_min": tensor_min_float(k),
            "selective_kv_write_max": tensor_max_float(k),
            "selective_kv_write_rms": tensor_rms_float(k),
            "selective_kv_value_rms": tensor_rms_float(v),
            "selective_kv_kv_write_rms": tensor_rms_float(kv_write),
            "selective_kv_k_state_rms": tensor_rms_float(k_state),
            "selective_kv_k_state_mean": tensor_mean_float(k_state),
            "selective_kv_k_state_min": tensor_min_float(k_state),
            "selective_kv_k_state_max": tensor_max_float(k_state),
            "selective_kv_kv_state_rms": tensor_rms_float(kv_state),
            "selective_kv_state_ratio_rms": tensor_rms_float(
                kv_state / k_state.abs().clamp_min(1.0e-6)
            ),
            "selective_kv_receptance_mean": tensor_mean_float(r),
            "selective_kv_receptance_std": tensor_std_float(r),
            "selective_kv_receptance_min": tensor_min_float(r),
            "selective_kv_receptance_max": tensor_max_float(r),
            "selective_kv_receptance_logit_mean": tensor_mean_float(receptance_logits),
            "selective_kv_receptance_logit_std": tensor_std_float(receptance_logits),
            "selective_kv_receptance_logit_min": tensor_min_float(receptance_logits),
            "selective_kv_receptance_logit_max": tensor_max_float(receptance_logits),
            "selective_kv_receptance_low_frac": tensor_mean_float((r < 0.05).float()),
            "selective_kv_receptance_high_frac": tensor_mean_float((r > 0.95).float()),
            "selective_kv_receptance_very_high_frac": tensor_mean_float((r > 0.99).float()),
            "selective_kv_read_raw_rms": tensor_rms_float(out),
            "selective_kv_read_rms": tensor_rms_float(out),
            "selective_kv_read_to_state_ratio": (
                tensor_rms_float(out)
                / max(
                    1.0e-6,
                    tensor_rms_float(kv_state / k_state.abs().clamp_min(1.0e-6)),
                )
            ),
            "selective_kv_output_scale": tensor_mean_float(scale),
        }

        if return_state:
            state_out = SequenceState(
                kv_state=kv_state[:, None, :],
                k_state=k_state[:, None, :],
                prev_zn=zn[:, -1:, :],
            )
            return z_comm, state_out

        return z_comm

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward_block(z, state_in=None, return_state=False)


def make_token_communication(cfg):
    if cfg.comm == "identity":
        return IdentityTokenCommunication(cfg)
    if cfg.comm == "gated_mlp":
        return GatedMLPCommunication(cfg)
    if cfg.comm == "causal_attn":
        return CausalSelfAttentionCommunication(cfg)
    if cfg.comm == "linear_attn":
        return LinearAttentionCommunication(cfg)
    if cfg.comm == "gated_linear_attn":
        return GatedLinearAttentionCommunication(cfg)
    if cfg.comm == "parallel_retention":
        return ParallelRetentionCommunication(cfg)
    if cfg.comm == "parallel_scan":
        return ParallelScanCommunication(cfg)
    if cfg.comm == "rwkv_token_mix":
        return RWKVTokenMixCommunication(cfg)
    if cfg.comm == "rwkv_time_mix":
        return RWKVTimeMixCommunication(cfg)
    if cfg.comm == "selective_scan":
        return SelectiveScanCommunication(cfg)
    if cfg.comm == "parallel_selective_scan":
        return ParallelSelectiveScanCommunication(cfg)
    raise ValueError(f"unknown comm={cfg.comm}")


def make_external_state_backend(cfg, communication: nn.Module):
    if cfg.state_backend == "none":
        return None
    if cfg.state_backend == "rwkv_time_mix":
        return RWKVTimeMixCommunication(cfg)
    if cfg.state_backend == "selective_scan":
        return StatefulSelectiveScanBackend(cfg)
    if cfg.state_backend == "selective_kv":
        return SelectiveKVStateBackend(cfg)
    raise ValueError(f"unknown state_backend={cfg.state_backend}")


def communication_forward_block(
    communication: nn.Module,
    z: torch.Tensor,
    state_in: Optional[SequenceState] = None,
    return_state: bool = False,
):
    if hasattr(communication, "forward_block"):
        return communication.forward_block(
            z,
            state_in=state_in,
            return_state=return_state,
        )

    z_comm = communication(z)
    if return_state:
        return z_comm, None
    return z_comm


def sequence_state_context(
    state: Optional[SequenceState],
    *,
    batch: int,
    seq_len: int,
    d_model: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if state is None:
        return None
    kv_state = state_tensor_to_bd(
        state.kv_state,
        batch=batch,
        d_model=d_model,
        name="SequenceState.kv_state",
        device=device,
        dtype=dtype,
    )
    k_state = state_tensor_to_bd(
        state.k_state,
        batch=batch,
        d_model=d_model,
        name="SequenceState.k_state",
        device=device,
        dtype=dtype,
    )
    read = kv_state / k_state.abs().clamp_min(1.0e-6)
    return read[:, None, :].expand(batch, seq_len, d_model)


def build_state_context(
    state: Optional[SequenceState],
    *,
    scale: float,
    backend_name: str,
    read_norm: str,
    batch: int,
    seq_len: int,
    d_model: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Convert persistent inter-block state into the cheap context used by f_theta.

    The raw context is diagnostic. The scaled context is the only state signal
    injected into the DEQ fixed-point solve.
    """
    raw_context = sequence_state_context(
        state,
        batch=batch,
        seq_len=seq_len,
        d_model=d_model,
        device=device,
        dtype=dtype,
    )
    if raw_context is None:
        scaled_context = None
    else:
        # Normalize the read signal, not the recurrent state. This keeps the
        # persistent memory intact while controlling what enters f_theta.
        scaled_context = normalize_read_tensor(raw_context, read_norm) * scale
    return raw_context, scaled_context


def state_recurrent_readout_and_write(
    *,
    communication: nn.Module,
    backend: Optional[nn.Module],
    z_star: torch.Tensor,
    state_in: Optional[SequenceState],
    output_mode: str,
    return_state: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[SequenceState], float]:
    """
    Apply the post-DEQ recurrent readout and optionally export next state.

    Contract:
    - communication(z*) prepares the block representation for the backend.
    - backend(..., state_in) can produce a readout for logits.
    - backend(..., state_in, return_state=True) also exports state_out.
    - write_only keeps the writer active but bypasses backend readout for logits.
    """
    z_for_logits = z_star
    z_backend_out = z_star
    z_comm_for_state = z_star
    state_out = None
    backend_calls = 0.0
    if backend is None:
        return z_for_logits, z_backend_out, z_comm_for_state, state_out, backend_calls

    z_comm_for_state = communication_forward_block(
        communication,
        z_star,
        state_in=None,
        return_state=False,
    )
    backend_calls = 1.0
    if return_state:
        z_backend_out, state_out = communication_forward_block(
            backend,
            z_comm_for_state,
            state_in=state_in,
            return_state=True,
        )
    else:
        z_backend_out = communication_forward_block(
            backend,
            z_comm_for_state,
            state_in=state_in,
            return_state=False,
        )

    if output_mode == "read_and_write":
        z_for_logits = z_backend_out
    elif output_mode == "write_only":
        z_for_logits = z_star
    else:
        raise ValueError(f"unknown state_output_mode={output_mode}")
    return z_for_logits, z_backend_out, z_comm_for_state, state_out, backend_calls


class CleanDEQCore(nn.Module):
    """
    f_theta(z, x)

    Versión mínima.

    No tiene:
    - convolución
    - attention
    - Mamba
    - FPM

    Solo mezcla:
    - estado actual z
    - input embedding x
    - estado RWKV congelado opcional
    - MLP token-wise
    """

    def __init__(self, cfg: CleanDEQConfig):
        super().__init__()
        self.cfg = cfg

        self.communication = make_token_communication(cfg)
        self.norm_z = RMSNorm(cfg.d_model)
        self.norm_x = RMSNorm(cfg.d_model)
        self.out_norm = RMSNorm(cfg.d_model)

        self.z_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.x_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm_state = RMSNorm(cfg.d_model)
        self.state_mod = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        nn.init.zeros_(self.state_mod.weight)

        hidden = cfg.d_model * cfg.mlp_mult
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, cfg.d_model),
        )
        self.state_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        z: torch.Tensor,
        x_b: torch.Tensor,
        state_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_comm = communication_forward_block(
            self.communication,
            z,
            state_in=None,
            return_state=False,
        )

        zn = self.norm_z(z_comm)
        xn = self.norm_x(x_b)

        z_part = self.z_proj(zn)
        x_part = self.x_proj(xn)
        if state_context is not None:
            if self.cfg.state_context_mode == "additive":
                h = z_part + x_part + self.state_proj(state_context)
            elif self.cfg.state_context_mode == "film":
                z_mod, x_mod, shift = self.state_mod(self.norm_state(state_context)).chunk(3, dim=-1)
                z_gain = 1.0 + 0.1 * torch.tanh(z_mod)
                x_gain = 1.0 + 0.1 * torch.tanh(x_mod)
                h = z_gain * z_part + x_gain * x_part + 0.1 * torch.tanh(shift)
            else:
                raise ValueError(f"unknown state_context_mode={self.cfg.state_context_mode}")
        else:
            h = z_part + x_part
        candidate = self.out_norm(h + self.mlp(h))

        # beta amortigua la actualización del punto fijo.
        return (1.0 - self.cfg.deq_beta) * z + self.cfg.deq_beta * candidate


class CleanDEQModel(nn.Module):
    def __init__(self, cfg: CleanDEQConfig):
        super().__init__()
        self.cfg = cfg

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.deq_core = CleanDEQCore(cfg)
        self.external_state_backend = make_external_state_backend(
            cfg,
            self.deq_core.communication,
        )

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
        z_prev: Optional[torch.Tensor],
        deq_warm_mode: str,
        warm_shift: int,
        state_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        z0 = build_deq_warm_start(
            x_b=x_b,
            z_prev=z_prev,
            mode=deq_warm_mode,
            shift=warm_shift,
        )
        def fixed_point_fn(z: torch.Tensor) -> torch.Tensor:
            return self.deq_core(z, x_b, state_context=state_context)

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
        z_prev: Optional[torch.Tensor] = None,
        state_in: Optional[SequenceState] = None,
        state_context_scale: float = 1.0,
        deq_warm_mode: str = "none",
        warm_shift: int = 1,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[SequenceState], dict]:
        x_b = self.embed(tokens_b)
        state_context_raw, state_context = build_state_context(
            state_in,
            scale=state_context_scale,
            backend_name=self.cfg.state_backend,
            read_norm=self.cfg.state_context_read_norm,
            batch=tokens_b.shape[0],
            seq_len=tokens_b.shape[1],
            d_model=self.cfg.d_model,
            device=x_b.device,
            dtype=x_b.dtype,
        )

        z_star, z0, deq_info = self.deq_solve(
            x_b=x_b,
            z_prev=z_prev,
            deq_warm_mode=deq_warm_mode,
            warm_shift=warm_shift,
            state_context=state_context,
        )

        (
            z_for_logits,
            z_backend_out,
            z_comm_for_state,
            state_out,
            state_backend_calls,
        ) = state_recurrent_readout_and_write(
            communication=self.deq_core.communication,
            backend=self.external_state_backend,
            z_star=z_star,
            state_in=state_in,
            output_mode=self.cfg.state_output_mode,
            return_state=return_state,
        )

        logits = self.lm_head(self.final_norm(z_for_logits))

        with torch.no_grad():
            f_z = self.deq_core(z_star, x_b, state_context=state_context)
            residual = f_z - z_star
            z_comm_audit = z_comm_for_state if self.external_state_backend is not None else communication_forward_block(
                self.deq_core.communication,
                z_star,
                state_in=None,
                return_state=False,
            )
            zn_audit = self.deq_core.norm_z(z_comm_audit)
            xn_audit = self.deq_core.norm_x(x_b)
            z_part_audit = self.deq_core.z_proj(zn_audit)
            x_part_audit = self.deq_core.x_proj(xn_audit)
            state_mod_z_gain_mean = 1.0
            state_mod_x_gain_mean = 1.0
            state_mod_shift_rms = 0.0
            state_additive_rms = 0.0
            state_injection_rms = 0.0
            if state_context is not None:
                if self.cfg.state_context_mode == "film":
                    z_mod, x_mod, shift = self.deq_core.state_mod(
                        self.deq_core.norm_state(state_context)
                    ).chunk(3, dim=-1)
                    z_gain = 1.0 + 0.1 * torch.tanh(z_mod)
                    x_gain = 1.0 + 0.1 * torch.tanh(x_mod)
                    shift_term = 0.1 * torch.tanh(shift)
                    h_audit = z_gain * z_part_audit + x_gain * x_part_audit + shift_term
                    state_mod_z_gain_mean = tensor_mean_float(z_gain)
                    state_mod_x_gain_mean = tensor_mean_float(x_gain)
                    state_mod_shift_rms = rms_float(shift_term)
                    state_injection_rms = rms_float(
                        h_audit - (z_part_audit + x_part_audit)
                    )
                elif self.cfg.state_context_mode == "additive":
                    additive_term = self.deq_core.state_proj(state_context)
                    h_audit = z_part_audit + x_part_audit + additive_term
                    state_additive_rms = rms_float(additive_term)
                    state_injection_rms = state_additive_rms
                else:
                    h_audit = z_part_audit + x_part_audit
            else:
                h_audit = z_part_audit + x_part_audit
            candidate_audit = self.deq_core.out_norm(h_audit + self.deq_core.mlp(h_audit))

        stats = {
            "deq_abs_lowest": to_float(deq_info.get("abs_lowest")),
            "deq_rel_lowest": to_float(deq_info.get("rel_lowest")),
            "deq_nstep": to_float(deq_info.get("nstep")),
            "deq_residual_rms": rms_float(residual),
            "z0_rms": rms_float(z0),
            "z_star_rms": rms_float(z_star),
            "x_rms": rms_float(x_b),
            "path_embed_rms": rms_float(x_b),
            "path_state_raw_context_rms": (
                rms_float(state_context_raw) if state_context_raw is not None else 0.0
            ),
            "path_state_scaled_context_rms": (
                rms_float(state_context) if state_context is not None else 0.0
            ),
            "path_deq_comm_rms": rms_float(z_comm_audit),
            "path_deq_comm_delta_rms": rms_float(z_comm_audit - z_star),
            "path_deq_z_part_rms": rms_float(z_part_audit),
            "path_deq_x_part_rms": rms_float(x_part_audit),
            "path_state_injection_rms": state_injection_rms,
            "path_deq_h_rms": rms_float(h_audit),
            "path_deq_candidate_rms": rms_float(candidate_audit),
            "path_post_comm_rms": (
                rms_float(z_comm_for_state) if self.external_state_backend is not None else 0.0
            ),
            "path_post_backend_out_rms": rms_float(z_backend_out),
            "path_post_backend_delta_rms": (
                rms_float(z_backend_out - z_comm_for_state)
                if self.external_state_backend is not None
                else 0.0
            ),
            "path_logits_input_rms": rms_float(z_for_logits),
            "path_logits_backend_bypass_delta_rms": rms_float(z_for_logits - z_backend_out),
            "path_logits_rms": rms_float(logits),
            "contract_state_context_adapter_rms": (
                rms_float(state_context) if state_context is not None else 0.0
            ),
            "contract_recurrent_readout_delta_rms": rms_float(z_backend_out - z_comm_for_state),
            "contract_state_writer_active": float(state_out is not None),
            "state_context_rms": rms_float(state_context) if state_context is not None else 0.0,
            "state_mod_z_gain_mean": state_mod_z_gain_mean,
            "state_mod_x_gain_mean": state_mod_x_gain_mean,
            "state_mod_shift_rms": state_mod_shift_rms,
            "state_additive_rms": state_additive_rms,
            "state_value_rms": rms_float(state_out.kv_state) if state_out is not None else 0.0,
            "state_den_rms": rms_float(state_out.k_state) if state_out is not None else 0.0,
            "state_prev_zn_rms": rms_float(state_out.prev_zn) if state_out is not None else 0.0,
            "state_ratio_rms": (
                rms_float(state_out.kv_state / state_out.k_state.abs().clamp_min(1.0e-6))
                if state_out is not None
                else 0.0
            ),
            "state_enabled": float(state_out is not None),
            "state_backend_calls_per_forward": state_backend_calls,
        }
        communication = self.deq_core.communication
        if hasattr(communication, "last_stats"):
            stats.update(getattr(communication, "last_stats"))
        backend = self.external_state_backend
        if backend is not None and hasattr(backend, "last_stats"):
            stats.update(getattr(backend, "last_stats"))

        return logits, z_star, state_out, stats


# ============================================================
# State helpers
# ============================================================

def build_deq_warm_start(
    x_b: torch.Tensor,
    z_prev: Optional[torch.Tensor],
    *,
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

    raise ValueError(f"unknown deq_warm_mode={mode}")


def detach_deq_state(z_star: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if z_star is None:
        return None
    return z_star.detach()


def detach_sequence_state(state: Optional[SequenceState]) -> Optional[SequenceState]:
    if state is None:
        return None
    return SequenceState(
        kv_state=state.kv_state.detach(),
        k_state=state.k_state.detach(),
        prev_zn=state.prev_zn.detach(),
    )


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


def reset_sequence_state_rows(
    state: Optional[SequenceState],
    reset_mask: Optional[torch.Tensor],
) -> Optional[SequenceState]:
    if state is None:
        return None
    if reset_mask is None or not bool(reset_mask.any()):
        return state

    mask = reset_mask.to(device=state.kv_state.device, dtype=torch.bool)
    kv = state.kv_state.clone()
    kk = state.k_state.clone()
    prev = state.prev_zn.clone()
    kv[mask] = 0
    kk[mask] = 0
    prev[mask] = 0
    return SequenceState(kv_state=kv, k_state=kk, prev_zn=prev)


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


@torch.no_grad()
def export_sequence_state(
    model: CleanDEQModel,
    z_star: torch.Tensor,
    state_in: Optional[SequenceState],
) -> Optional[SequenceState]:
    _, _, _, state_out, _ = state_recurrent_readout_and_write(
        communication=model.deq_core.communication,
        backend=model.external_state_backend,
        z_star=z_star.detach(),
        state_in=state_in,
        output_mode=model.cfg.state_output_mode,
        return_state=True,
    )
    return state_out


# ============================================================
# Eval / generation
# ============================================================

@torch.no_grad()
def evaluate_random_windows(
    model: CleanDEQModel,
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

        logits, _, _, _ = model(
            x,
            z_prev=None,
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
    model: CleanDEQModel,
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    steps: int,
    seed: int,
    stream_advance: int,
    *,
    deq_warm_mode: str,
    warm_shift: int,
    sequence_stateful: bool,
    state_context_scale: float = 1.0,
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

    deq_state = None
    rwkv_state = None
    total = 0.0
    total_without_readout = 0.0
    readout_audit_count = 0
    ce_pos_sum = torch.zeros(seq_len, device=device)
    ce_without_readout_pos_sum = torch.zeros(seq_len, device=device)
    ce_pos_count = 0

    for _ in range(steps):
        x, y, reset_mask = batcher.next()

        deq_state = reset_deq_state_rows(deq_state, reset_mask)
        rwkv_state = reset_sequence_state_rows(rwkv_state, reset_mask)

        logits, z_star, state_out, _ = model(
            x,
            z_prev=deq_state,
            state_in=rwkv_state if sequence_stateful else None,
            state_context_scale=state_context_scale,
            deq_warm_mode=deq_warm_mode,
            warm_shift=warm_shift,
            return_state=sequence_stateful,
        )

        loss = F.cross_entropy(
            logits.view(-1, model.cfg.vocab_size),
            y.reshape(-1),
        )

        total += float(loss.cpu())
        if sequence_stateful and model.external_state_backend is not None:
            logits_without_readout = model.lm_head(model.final_norm(z_star))
            loss_without_readout = F.cross_entropy(
                logits_without_readout.view(-1, model.cfg.vocab_size),
                y.reshape(-1),
            )
            total_without_readout += float(loss_without_readout.cpu())
            ce_pos = F.cross_entropy(
                logits.transpose(1, 2),
                y,
                reduction="none",
            )
            ce_without_readout_pos = F.cross_entropy(
                logits_without_readout.transpose(1, 2),
                y,
                reduction="none",
            )
            ce_pos_sum += ce_pos.mean(dim=0)
            ce_without_readout_pos_sum += ce_without_readout_pos.mean(dim=0)
            ce_pos_count += 1
            readout_audit_count += 1

        deq_state = detach_deq_state(z_star) if deq_warm_mode != "none" else None
        if sequence_stateful:
            if state_out is None:
                raise RuntimeError("Expected external state_out during stateful eval, got None")
            rwkv_state = detach_sequence_state(state_out)
        else:
            rwkv_state = None

    if was_training:
        model.train()

    avg = total / max(1, steps)
    ppl = float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))
    audit = {}
    if readout_audit_count > 0:
        avg_without_readout = total_without_readout / readout_audit_count
        audit["eval_stateful_without_readout_loss"] = avg_without_readout
        audit["eval_stateful_without_readout_ppl"] = float(
            torch.exp(torch.tensor(avg_without_readout)).clamp(max=1.0e6)
        )
        audit["eval_stateful_readout_loss_gain"] = avg_without_readout - avg
        if ce_pos_count > 0:
            ce_by_pos = ce_pos_sum / ce_pos_count
            ce_without_by_pos = ce_without_readout_pos_sum / ce_pos_count
            gain_by_pos = ce_without_by_pos - ce_by_pos
            q = max(1, seq_len // 4)
            first = slice(0, q)
            mid1 = slice(q, min(2 * q, seq_len))
            mid2 = slice(min(2 * q, seq_len), min(3 * q, seq_len))
            last = slice(min(3 * q, seq_len), seq_len)
            audit["eval_stateful_ce_pos_first"] = float(ce_by_pos[first].mean().cpu())
            audit["eval_stateful_ce_pos_mid1"] = float(ce_by_pos[mid1].mean().cpu())
            audit["eval_stateful_ce_pos_mid2"] = float(ce_by_pos[mid2].mean().cpu())
            audit["eval_stateful_ce_pos_last"] = float(ce_by_pos[last].mean().cpu())
            audit["eval_stateful_without_readout_ce_pos_first"] = float(
                ce_without_by_pos[first].mean().cpu()
            )
            audit["eval_stateful_without_readout_ce_pos_mid1"] = float(
                ce_without_by_pos[mid1].mean().cpu()
            )
            audit["eval_stateful_without_readout_ce_pos_mid2"] = float(
                ce_without_by_pos[mid2].mean().cpu()
            )
            audit["eval_stateful_without_readout_ce_pos_last"] = float(
                ce_without_by_pos[last].mean().cpu()
            )
            audit["eval_stateful_readout_gain_pos_first"] = float(
                gain_by_pos[first].mean().cpu()
            )
            audit["eval_stateful_readout_gain_pos_mid1"] = float(
                gain_by_pos[mid1].mean().cpu()
            )
            audit["eval_stateful_readout_gain_pos_mid2"] = float(
                gain_by_pos[mid2].mean().cpu()
            )
            audit["eval_stateful_readout_gain_pos_last"] = float(
                gain_by_pos[last].mean().cpu()
            )
            audit["eval_stateful_readout_gain_pos_max"] = float(gain_by_pos.max().cpu())
            audit["eval_stateful_readout_gain_pos_min"] = float(gain_by_pos.min().cpu())
    return avg, ppl, audit


@torch.no_grad()
def generate(
    model: CleanDEQModel,
    prompt: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    context_len: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    sequence_stateful: bool = False,
    state_context_scale: float = 1.0,
) -> torch.Tensor:
    was_training = model.training
    model.eval()

    generated = [int(v) for v in prompt.tolist()]
    rwkv_state = None
    next_logits = None

    if sequence_stateful and generated:
        for start in range(0, len(generated), max(1, context_len)):
            prompt_block = torch.tensor(
                generated[start : start + max(1, context_len)],
                dtype=torch.long,
                device=device,
            ).view(1, -1)

            logits, _, state_out, _ = model(
                prompt_block,
                z_prev=None,
                state_in=rwkv_state,
                state_context_scale=state_context_scale,
                deq_warm_mode="none",
                return_state=True,
            )
            if state_out is None:
                raise RuntimeError("Expected external state_out during stateful generation prefill, got None")
            rwkv_state = detach_sequence_state(state_out)
            next_logits = logits[:, -1, :]

    for _ in range(max_new_tokens):
        if sequence_stateful:
            if next_logits is None:
                context = torch.tensor(
                    generated[-1:],
                    dtype=torch.long,
                    device=device,
                ).view(1, -1)
                logits, _, state_out, _ = model(
                    context,
                    z_prev=None,
                    state_in=rwkv_state,
                    state_context_scale=state_context_scale,
                    deq_warm_mode="none",
                    return_state=True,
                )
                if state_out is None:
                    raise RuntimeError("Expected external state_out during stateful generation, got None")
                rwkv_state = detach_sequence_state(state_out)
                next_logits = logits[:, -1, :]
        else:
            context = torch.tensor(
                generated[-max(1, context_len):],
                dtype=torch.long,
                device=device,
            ).view(1, -1)

            logits, _, _, _ = model(
                context,
                z_prev=None,
                deq_warm_mode="none",
            )

            next_logits = logits[:, -1, :]

        next_logits = next_logits / max(temperature, 1.0e-6)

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
        next_logits = None

        if sequence_stateful:
            context = torch.tensor([next_token], dtype=torch.long, device=device).view(1, -1)
            logits, _, state_out, _ = model(
                context,
                z_prev=None,
                state_in=rwkv_state,
                state_context_scale=state_context_scale,
                deq_warm_mode="none",
                return_state=True,
            )
            if state_out is None:
                raise RuntimeError("Expected external state_out during stateful generation, got None")
            rwkv_state = detach_sequence_state(state_out)
            next_logits = logits[:, -1, :]

    if was_training:
        model.train()

    return torch.tensor(generated, dtype=torch.long)


def save_checkpoint(
    model: CleanDEQModel,
    opt: torch.optim.Optimizer,
    cfg: CleanDEQConfig,
    args,
    step: int,
    best_val: Optional[float] = None,
) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = "best" if best_val is not None else f"step{step}"
    path = out_dir / f"clean_deq_{suffix}.pt"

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
    parser = argparse.ArgumentParser(description="AIDEEN clean minimal DEQ trainer")
    raw_argv = sys.argv[1:]

    def was_passed(flag: str) -> bool:
        return flag in raw_argv or any(arg.startswith(flag + "=") for arg in raw_argv)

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

    parser.add_argument("--mlp-mult", type=int, default=4)

    parser.add_argument(
        "--deq-warm-mode",
        choices=("none", "previous_z", "shifted"),
        default="none",
    )
    parser.add_argument("--warm-shift", type=int, default=1)
    parser.add_argument(
        "--aideen",
        action="store_true",
        help=(
            "Use the explicit AIDEEN candidate path: --comm rwkv_token_mix "
            "--state-backend selective_kv --state-context-mode film "
            "--state-output-mode read_and_write --selective-kv-decay-mode logit_mod "
            "--selective-kv-decay-min 0.10 --selective-kv-decay-max 0.95 "
            "--z-star-aux-weight 0.025."
        ),
    )
    parser.add_argument(
        "--comm",
        choices=(
            "identity",
            "gated_mlp",
            "causal_attn",
            "linear_attn",
            "gated_linear_attn",
            "parallel_retention",
            "parallel_scan",
            "rwkv_token_mix",
            "rwkv_time_mix",
            "selective_scan",
            "parallel_selective_scan",
        ),
        default="identity",
    )
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--z-star-aux-weight",
        type=float,
        default=0.0,
        help=(
            "Optional auxiliary CE loss from lm_head(final_norm(z_star)). "
            "Use this to pressure the DEQ fixed point to be predictive before "
            "the post-DEQ recurrent readout. Default 0 keeps baseline training."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument("--eval-stateful", action="store_true")
    parser.add_argument(
        "--state-backend",
        choices=(
            "none",
            "rwkv_time_mix",
            "selective_scan",
            "selective_kv",
        ),
        default="none",
    )
    parser.add_argument("--state-scale", type=float, default=1.0)
    parser.add_argument(
        "--state-context-mode",
        choices=("additive", "film"),
        default="film",
        help=(
            "How the persistent state context conditions the DEQ core: "
            "additive reproduces the simple state projection baseline; "
            "film uses bounded feature-wise modulation."
        ),
    )
    parser.add_argument(
        "--state-output-mode",
        choices=("read_and_write", "write_only"),
        default="read_and_write",
        help=(
            "read_and_write lets the external backend transform z* before logits "
            "and export state. write_only exports state but feeds z* directly to logits."
        ),
    )
    parser.add_argument(
        "--scan-impl",
        choices=("loop", "parallel_prefix", "chunked"),
        default="loop",
    )
    parser.add_argument("--scan-chunk-size", type=int, default=32)
    parser.add_argument(
        "--selective-kv-fixed-decay",
        action="store_true",
    )
    parser.add_argument(
        "--selective-kv-decay-mode",
        choices=("current", "logit_mod"),
        default="current",
        help=(
            "Selective-KV decay parameterization. current uses base_decay * token_decay; "
            "logit_mod uses sigmoid(base_decay_logit + token_delta)."
        ),
    )
    parser.add_argument(
        "--selective-kv-no-write-gate",
        action="store_true",
    )
    parser.add_argument(
        "--selective-kv-no-local-conv",
        action="store_true",
    )
    parser.add_argument(
        "--selective-kv-output-scale-init",
        type=float,
        default=-1.0,
    )
    parser.add_argument(
        "--selective-kv-decay-init",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--selective-kv-decay-min",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--selective-kv-decay-max",
        type=float,
        default=0.98,
    )
    parser.add_argument(
        "--selective-kv-receptance-logit-scale",
        type=float,
        default=1.0,
        help=(
            "Experimental selective-KV read gate calibration. Multiplies the "
            "receptance logits before sigmoid. Default 1.0 preserves baseline."
        ),
    )
    parser.add_argument(
        "--selective-kv-receptance-logit-bias",
        type=float,
        default=0.0,
        help=(
            "Experimental selective-KV read gate calibration. Adds a bias to "
            "receptance logits before sigmoid. Default 0.0 preserves baseline."
        ),
    )
    parser.add_argument(
        "--state-context-read-norm",
        choices=("none", "rms"),
        default="none",
        help="Normalize only the persistent state read injected into the DEQ context.",
    )
    parser.add_argument("--debug-finite-checks", action="store_true")


    parser.add_argument("--generate-every", type=int, default=0)
    parser.add_argument("--generate-len", type=int, default=200)
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)

    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/clean_deq"))

    args = parser.parse_args()

    if args.aideen:
        if was_passed("--comm") and args.comm != "rwkv_token_mix":
            raise ValueError("--aideen conflicts with explicit --comm; use --comm rwkv_token_mix")
        if was_passed("--state-backend") and args.state_backend != "selective_kv":
            raise ValueError(
                "--aideen conflicts with explicit --state-backend; "
                "use --state-backend selective_kv"
            )
        if was_passed("--state-context-mode") and args.state_context_mode != "film":
            raise ValueError("--aideen conflicts with explicit --state-context-mode; use --state-context-mode film")
        if was_passed("--state-output-mode") and args.state_output_mode != "read_and_write":
            raise ValueError(
                "--aideen conflicts with explicit --state-output-mode; "
                "use --state-output-mode read_and_write"
            )
        if was_passed("--selective-kv-decay-mode") and args.selective_kv_decay_mode != "logit_mod":
            raise ValueError(
                "--aideen conflicts with explicit selective-kv decay mode; "
                "use --selective-kv-decay-mode logit_mod"
            )
        if was_passed("--z-star-aux-weight") and args.z_star_aux_weight != 0.025:
            raise ValueError(
                "--aideen conflicts with explicit z-star aux weight; "
                "use --z-star-aux-weight 0.025"
            )
        if was_passed("--selective-kv-decay-min") and args.selective_kv_decay_min != 0.10:
            raise ValueError(
                "--aideen conflicts with explicit selective-kv decay min; "
                "use --selective-kv-decay-min 0.10"
            )
        if was_passed("--selective-kv-decay-max") and args.selective_kv_decay_max != 0.95:
            raise ValueError(
                "--aideen conflicts with explicit selective-kv decay max; "
                "use --selective-kv-decay-max 0.95"
            )
        args.comm = "rwkv_token_mix"
        args.state_backend = "selective_kv"
        args.state_context_mode = "film"
        args.state_output_mode = "read_and_write"
        args.selective_kv_decay_mode = "logit_mod"
        args.selective_kv_decay_min = 0.10
        args.selective_kv_decay_max = 0.95
        args.z_star_aux_weight = 0.025
        if not was_passed("--state-context-read-norm"):
            args.state_context_read_norm = "rms"
        if not was_passed("--scan-impl"):
            args.scan_impl = "chunked"
        if not was_passed("--scan-chunk-size"):
            args.scan_chunk_size = 32
        if not was_passed("--deq-beta"):
            args.deq_beta = 0.4
        if not was_passed("--state-scale"):
            args.state_scale = 0.05
        if not was_passed("--batch-mode"):
            args.batch_mode = "contiguous"
        if not was_passed("--stream-advance"):
            args.stream_advance = args.seq_len

    if (
        args.state_backend in ("selective_scan", "selective_kv")
        and args.scan_impl == "parallel_prefix"
    ):
        raise ValueError(
            "--scan-impl parallel_prefix is validation-only for selective KV state backends. "
            "It can produce NaN through cumprod/cumsum prefix division at seq_len=128. "
            "Use --scan-impl loop or --scan-impl chunked for train/eval runs."
        )

    stateful = args.state_backend != "none"

    torch.manual_seed(args.seed)

    requested_device = choose_device(args.device)

    all_tokens = load_byte_tokens(args.corpus)
    train_tokens, val_tokens = split_train_val(all_tokens, args.val_frac)

    actual_stream_advance = args.seq_len if args.stream_advance <= 0 else args.stream_advance

    cfg = CleanDEQConfig(
        vocab_size=256,
        d_model=args.d_model,
        deq_iters=args.deq_iters,
        deq_tol=args.deq_tol,
        deq_beta=args.deq_beta,
        deq_f_solver=args.deq_f_solver,
        deq_b_solver=args.deq_b_solver,
        mlp_mult=args.mlp_mult,
        comm=args.comm,
        state_backend=args.state_backend,
        state_context_mode=args.state_context_mode,
        state_output_mode=args.state_output_mode,
        scan_impl=args.scan_impl,
        scan_chunk_size=args.scan_chunk_size,
        n_heads=args.n_heads,
        selective_kv_dynamic_decay=not args.selective_kv_fixed_decay,
        selective_kv_write_gate=not args.selective_kv_no_write_gate,
        selective_kv_local_conv=not args.selective_kv_no_local_conv,
        selective_kv_decay_mode=args.selective_kv_decay_mode,
        selective_kv_output_scale_init=args.selective_kv_output_scale_init,
        selective_kv_decay_init=args.selective_kv_decay_init,
        selective_kv_decay_min=args.selective_kv_decay_min,
        selective_kv_decay_max=args.selective_kv_decay_max,
        selective_kv_receptance_logit_scale=args.selective_kv_receptance_logit_scale,
        selective_kv_receptance_logit_bias=args.selective_kv_receptance_logit_bias,
        state_context_read_norm=args.state_context_read_norm,
        debug_finite_checks=args.debug_finite_checks,
    )

    model = CleanDEQModel(cfg).to(requested_device)
    device = requested_device

    with torch.no_grad():
        probe = torch.zeros(1, 1, dtype=torch.long, device=device)
        model(probe)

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
        "clean_deq_train "
        f"corpus={args.corpus} tokens={all_tokens.numel()} "
        f"train_tokens={train_tokens.numel()} val_tokens={val_tokens.numel()} "
        f"device={device} params_total={params_total} params_trainable={params_trainable} "
        f"batch={args.batch_size} seq_len={args.seq_len} batch_mode={args.batch_mode} "
        f"stream_advance={actual_stream_advance} d_model={args.d_model} "
        f"deq_iters={args.deq_iters} deq_beta={args.deq_beta} deq_tol={args.deq_tol} "
        f"torchdeq={int(get_deq is not None)} "
        f"comm={args.comm} n_heads={args.n_heads} "
        f"state_backend={args.state_backend} "
        f"state_context_mode={args.state_context_mode} "
        f"state_output_mode={args.state_output_mode} "
        f"scan_impl={args.scan_impl} scan_chunk_size={args.scan_chunk_size} "
        f"stateful={int(stateful)} "
        f"state_scale={args.state_scale} "
        f"aideen={int(args.aideen)} "
        f"selective_kv_dynamic_decay={int(not args.selective_kv_fixed_decay)} "
        f"selective_kv_decay_mode={args.selective_kv_decay_mode} "
        f"selective_kv_write_gate={int(not args.selective_kv_no_write_gate)} "
        f"selective_kv_local_conv={int(not args.selective_kv_no_local_conv)} "
        f"selective_kv_output_scale_init={args.selective_kv_output_scale_init} "
        f"selective_kv_decay_init={args.selective_kv_decay_init} "
        f"selective_kv_decay_min={args.selective_kv_decay_min} "
        f"selective_kv_decay_max={args.selective_kv_decay_max} "
        f"selective_kv_receptance_logit_scale={args.selective_kv_receptance_logit_scale} "
        f"selective_kv_receptance_logit_bias={args.selective_kv_receptance_logit_bias} "
        f"state_context_read_norm={args.state_context_read_norm} "
        f"z_star_aux_weight={args.z_star_aux_weight} "
        f"debug_finite_checks={int(args.debug_finite_checks)} "
        f"deq_warm_mode={args.deq_warm_mode} warm_shift={args.warm_shift} "
        f"sequence_stateful={int(stateful)} "
        f"state_context_scale={args.state_scale} "
    )

    print(
        f"communication: {args.comm}; "
        f"state_backend={args.state_backend}; no Mamba, no FPM"
    )
    print(AIDEEN_ARCHITECTURE_CONTRACT)

    running = 0.0
    running_count = 0
    last_log_time = time.perf_counter()

    deq_state = None
    rwkv_state = None
    best_val = None

    for step in range(1, args.steps + 1):
        if args.batch_mode == "random":
            x, y = make_random_batch(
                train_tokens,
                args.batch_size,
                args.seq_len,
                device,
            )

            deq_state = None
            rwkv_state = None
            reset_rate = 1.0
            state_reset_rate = 1.0 if stateful else 0.0

        else:
            assert stream_batcher is not None
            x, y, reset_mask = stream_batcher.next()

            reset_rate = float(reset_mask.float().mean().cpu())
            deq_state = reset_deq_state_rows(deq_state, reset_mask)
            rwkv_state = reset_sequence_state_rows(rwkv_state, reset_mask)
            state_reset_rate = reset_rate if stateful else 0.0

        logits, z_star, state_out, stats = model(
            x,
            z_prev=deq_state,
            state_in=rwkv_state if stateful else None,
            state_context_scale=args.state_scale,
            deq_warm_mode=args.deq_warm_mode,
            warm_shift=args.warm_shift,
            return_state=args.batch_mode == "contiguous" and stateful,
        )
        assert_finite_tensor("train.logits", logits, args.debug_finite_checks)
        assert_finite_tensor("train.z_star", z_star, args.debug_finite_checks)

        main_loss = F.cross_entropy(
            logits.view(-1, cfg.vocab_size),
            y.reshape(-1),
        )
        loss = main_loss
        z_star_aux_loss = None
        if args.z_star_aux_weight > 0.0:
            z_star_logits = model.lm_head(model.final_norm(z_star))
            z_star_aux_loss = F.cross_entropy(
                z_star_logits.view(-1, cfg.vocab_size),
                y.reshape(-1),
            )
            loss = main_loss + args.z_star_aux_weight * z_star_aux_loss
        assert_finite_tensor("train.loss", loss, args.debug_finite_checks)
        if z_star_aux_loss is not None:
            assert_finite_tensor("train.z_star_aux_loss", z_star_aux_loss, args.debug_finite_checks)
            stats["z_star_aux_loss"] = float(z_star_aux_loss.detach().cpu())
        else:
            stats["z_star_aux_loss"] = 0.0
        stats["main_loss"] = float(main_loss.detach().cpu())
        stats["z_star_aux_weight"] = float(args.z_star_aux_weight)

        opt.zero_grad(set_to_none=True)
        loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        opt.step()

        deq_state = (
            detach_deq_state(z_star)
            if args.batch_mode == "contiguous" and args.deq_warm_mode != "none"
            else None
        )
        if args.batch_mode == "contiguous" and stateful:
            if state_out is None:
                raise RuntimeError("Expected external state_out, got None")
            rwkv_state = detach_sequence_state(state_out)
            stats["state_value_rms"] = rms_float(rwkv_state.kv_state)
            stats["state_den_rms"] = rms_float(rwkv_state.k_state)
            stats["state_prev_zn_rms"] = rms_float(rwkv_state.prev_zn)
            stats["state_ratio_rms"] = rms_float(
                rwkv_state.kv_state / rwkv_state.k_state.abs().clamp_min(1.0e-6)
            )
            stats["state_enabled"] = 1.0
        else:
            rwkv_state = None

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
            aideen_log = ""
            if "rwkv_token_mix_value_rms" in stats:
                aideen_log += (
                    f" rwkv_token_mix_value_rms={stats['rwkv_token_mix_value_rms']:.6f}"
                    f" rwkv_token_mix_delta_rms={stats['rwkv_token_mix_delta_rms']:.6f}"
                    f" rwkv_token_mix_output_scale={stats['rwkv_token_mix_output_scale']:.6f}"
                )
            if "selective_kv_decay_mean" in stats:
                aideen_log += (
                    f" selective_kv_decay_mean={stats['selective_kv_decay_mean']:.6f}"
                    f" selective_kv_decay_min={stats['selective_kv_decay_min']:.6f}"
                    f" selective_kv_decay_max={stats['selective_kv_decay_max']:.6f}"
                    f" selective_kv_decay_std={stats['selective_kv_decay_std']:.6f}"
                    f" selective_kv_decay_low_frac={stats['selective_kv_decay_low_frac']:.6f}"
                    f" selective_kv_decay_high_frac={stats['selective_kv_decay_high_frac']:.6f}"
                    f" selective_kv_write_mean={stats['selective_kv_write_mean']:.6f}"
                    f" selective_kv_write_std={stats['selective_kv_write_std']:.6f}"
                    f" selective_kv_write_min={stats['selective_kv_write_min']:.6f}"
                    f" selective_kv_write_max={stats['selective_kv_write_max']:.6f}"
                    f" selective_kv_write_rms={stats['selective_kv_write_rms']:.6f}"
                    f" selective_kv_value_rms={stats['selective_kv_value_rms']:.6f}"
                    f" selective_kv_kv_write_rms={stats['selective_kv_kv_write_rms']:.6f}"
                    f" selective_kv_k_state_rms={stats['selective_kv_k_state_rms']:.6f}"
                    f" selective_kv_k_state_mean={stats['selective_kv_k_state_mean']:.6f}"
                    f" selective_kv_k_state_min={stats['selective_kv_k_state_min']:.6f}"
                    f" selective_kv_k_state_max={stats['selective_kv_k_state_max']:.6f}"
                    f" selective_kv_kv_state_rms={stats['selective_kv_kv_state_rms']:.6f}"
                    f" selective_kv_state_ratio_rms={stats['selective_kv_state_ratio_rms']:.6f}"
                    f" selective_kv_receptance_mean={stats['selective_kv_receptance_mean']:.6f}"
                    f" selective_kv_receptance_std={stats['selective_kv_receptance_std']:.6f}"
                    f" selective_kv_receptance_min={stats['selective_kv_receptance_min']:.6f}"
                    f" selective_kv_receptance_max={stats['selective_kv_receptance_max']:.6f}"
                    f" selective_kv_receptance_logit_mean={stats['selective_kv_receptance_logit_mean']:.6f}"
                    f" selective_kv_receptance_logit_std={stats['selective_kv_receptance_logit_std']:.6f}"
                    f" selective_kv_receptance_logit_min={stats['selective_kv_receptance_logit_min']:.6f}"
                    f" selective_kv_receptance_logit_max={stats['selective_kv_receptance_logit_max']:.6f}"
                    f" selective_kv_receptance_low_frac={stats['selective_kv_receptance_low_frac']:.6f}"
                    f" selective_kv_receptance_high_frac={stats['selective_kv_receptance_high_frac']:.6f}"
                    f" selective_kv_receptance_very_high_frac={stats['selective_kv_receptance_very_high_frac']:.6f}"
                    f" selective_kv_read_raw_rms={stats['selective_kv_read_raw_rms']:.6f}"
                    f" selective_kv_read_rms={stats['selective_kv_read_rms']:.6f}"
                    f" selective_kv_read_to_state_ratio={stats['selective_kv_read_to_state_ratio']:.6f}"
                    f" selective_kv_output_scale={stats['selective_kv_output_scale']:.6f}"
                )

            print(
                f"step={step} "
                f"loss={loss.item():.4f} ppl_proxy={ppl:.2f} "
                f"main_loss={stats['main_loss']:.4f} "
                f"z_star_aux_loss={stats['z_star_aux_loss']:.4f} "
                f"z_star_aux_weight={stats['z_star_aux_weight']:.4f} "
                f"avg_window_loss={avg:.4f} "
                f"deq_abs={stats['deq_abs_lowest']:.6f} "
                f"deq_rel={stats['deq_rel_lowest']:.6f} "
                f"deq_nstep={stats['deq_nstep']:.1f} "
                f"deq_residual={stats['deq_residual_rms']:.6f} "
                f"z0_rms={stats['z0_rms']:.6f} "
                f"z_star_rms={stats['z_star_rms']:.6f} "
                f"x_rms={stats['x_rms']:.6f} "
                f"path_embed_rms={stats['path_embed_rms']:.6f} "
                f"path_state_raw_context_rms={stats['path_state_raw_context_rms']:.6f} "
                f"path_state_scaled_context_rms={stats['path_state_scaled_context_rms']:.6f} "
                f"path_deq_comm_rms={stats['path_deq_comm_rms']:.6f} "
                f"path_deq_comm_delta_rms={stats['path_deq_comm_delta_rms']:.6f} "
                f"path_deq_z_part_rms={stats['path_deq_z_part_rms']:.6f} "
                f"path_deq_x_part_rms={stats['path_deq_x_part_rms']:.6f} "
                f"path_state_injection_rms={stats['path_state_injection_rms']:.6f} "
                f"path_deq_h_rms={stats['path_deq_h_rms']:.6f} "
                f"path_deq_candidate_rms={stats['path_deq_candidate_rms']:.6f} "
                f"path_post_comm_rms={stats['path_post_comm_rms']:.6f} "
                f"path_post_backend_out_rms={stats['path_post_backend_out_rms']:.6f} "
                f"path_post_backend_delta_rms={stats['path_post_backend_delta_rms']:.6f} "
                f"path_logits_input_rms={stats['path_logits_input_rms']:.6f} "
                f"path_logits_backend_bypass_delta_rms={stats['path_logits_backend_bypass_delta_rms']:.6f} "
                f"path_logits_rms={stats['path_logits_rms']:.6f} "
                f"contract_state_context_adapter_rms={stats['contract_state_context_adapter_rms']:.6f} "
                f"contract_recurrent_readout_delta_rms={stats['contract_recurrent_readout_delta_rms']:.6f} "
                f"contract_state_writer_active={stats['contract_state_writer_active']:.0f} "
                f"reset_rate={reset_rate:.3f} "
                f"state_reset_rate={state_reset_rate:.3f} "
                f"state_enabled={stats['state_enabled']:.0f} "
                f"state_context_rms={stats['state_context_rms']:.6f} "
                f"state_mod_z_gain_mean={stats['state_mod_z_gain_mean']:.6f} "
                f"state_mod_x_gain_mean={stats['state_mod_x_gain_mean']:.6f} "
                f"state_mod_shift_rms={stats['state_mod_shift_rms']:.6f} "
                f"state_additive_rms={stats['state_additive_rms']:.6f} "
                f"state_backend_calls_per_forward={stats['state_backend_calls_per_forward']:.0f} "
                f"state_value_rms={stats['state_value_rms']:.6f} "
                f"state_den_rms={stats['state_den_rms']:.6f} "
                f"state_prev_zn_rms={stats['state_prev_zn_rms']:.6f} "
                f"state_ratio_rms={stats['state_ratio_rms']:.6f} "
                f"{aideen_log} "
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
            )

            print(
                f"eval step={step} "
                f"eval_random_loss={eval_loss:.4f} "
                f"eval_random_ppl={eval_ppl:.2f}"
            )

            if args.eval_stateful:
                (
                    eval_stateful_loss,
                    eval_stateful_ppl,
                    eval_stateful_audit,
                ) = evaluate_contiguous_streams(
                    model,
                    val_tokens,
                    args.batch_size,
                    args.seq_len,
                    device,
                    args.eval_steps,
                    seed=args.seed + 10_000 + step,
                    stream_advance=actual_stream_advance,
                    deq_warm_mode=args.deq_warm_mode,
                    warm_shift=args.warm_shift,
                    sequence_stateful=stateful,
                    state_context_scale=args.state_scale,
                )

                readout_log = ""
                if eval_stateful_audit:
                    readout_log = (
                        " "
                        f"without_readout_loss="
                        f"{eval_stateful_audit['eval_stateful_without_readout_loss']:.4f} "
                        f"without_readout_ppl="
                        f"{eval_stateful_audit['eval_stateful_without_readout_ppl']:.2f} "
                        f"readout_loss_gain="
                        f"{eval_stateful_audit['eval_stateful_readout_loss_gain']:+.6f}"
                    )
                    if "eval_stateful_readout_gain_pos_first" in eval_stateful_audit:
                        readout_log += (
                            " "
                            f"ce_pos_first={eval_stateful_audit['eval_stateful_ce_pos_first']:.4f} "
                            f"ce_pos_mid1={eval_stateful_audit['eval_stateful_ce_pos_mid1']:.4f} "
                            f"ce_pos_mid2={eval_stateful_audit['eval_stateful_ce_pos_mid2']:.4f} "
                            f"ce_pos_last={eval_stateful_audit['eval_stateful_ce_pos_last']:.4f} "
                            f"without_ce_pos_first="
                            f"{eval_stateful_audit['eval_stateful_without_readout_ce_pos_first']:.4f} "
                            f"without_ce_pos_mid1="
                            f"{eval_stateful_audit['eval_stateful_without_readout_ce_pos_mid1']:.4f} "
                            f"without_ce_pos_mid2="
                            f"{eval_stateful_audit['eval_stateful_without_readout_ce_pos_mid2']:.4f} "
                            f"without_ce_pos_last="
                            f"{eval_stateful_audit['eval_stateful_without_readout_ce_pos_last']:.4f} "
                            f"readout_gain_pos_first="
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_first']:+.6f} "
                            f"readout_gain_pos_mid1="
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_mid1']:+.6f} "
                            f"readout_gain_pos_mid2="
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_mid2']:+.6f} "
                            f"readout_gain_pos_last="
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_last']:+.6f} "
                            f"readout_gain_pos_min="
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_min']:+.6f} "
                            f"readout_gain_pos_max="
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_max']:+.6f}"
                        )

                print(
                    f"eval_stateful step={step} "
                    f"loss={eval_stateful_loss:.4f} "
                    f"ppl={eval_stateful_ppl:.2f} "
                    f"deq_warm_mode={args.deq_warm_mode}"
                    f"{readout_log}"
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
                sequence_stateful=stateful,
                state_context_scale=args.state_scale,
            )

            text = bytes(out_tokens.tolist()).decode("utf-8", errors="replace")
            print(f"generate step={step} prompt={args.prompt!r}\n{text}")

        if args.save_every > 0 and step % args.save_every == 0:
            path = save_checkpoint(model, opt, cfg, args, step)
            print(f"checkpoint step={step} path={path}")


if __name__ == "__main__":
    main()
