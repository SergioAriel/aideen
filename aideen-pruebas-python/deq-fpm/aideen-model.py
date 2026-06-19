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
    "post_deq_adapter/readout -> lm_head, with state_writer exporting next state. "
    "--comm owns intra-block communication only; --state-backend owns "
    "post-DEQ readout and state writing; --post-deq-adapter owns any "
    "optional interface transform between z* and the backend."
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
    deq_core_predictive_conv: bool = False
    deq_core_predictive_kernel_size: int = 3
    deq_core_predictive_scale_init: float = -2.0
    deq_core_kv_readout: bool = False
    deq_core_kv_readout_scale_init: float = -1.5
    deq_core_step_gate: bool = False
    deq_core_step_gate_bias: float = 2.0
    deq_core_scaled_delta: bool = False
    deq_core_delta_scale_init: float = -1.5
    deq_core_candidate_gate: bool = False
    deq_core_candidate_gate_bias: float = 2.0
    deq_core_predictive_branch: bool = False
    deq_core_predictive_branch_rank: int = 32
    deq_core_predictive_branch_scale_init: float = -2.0
    comm: str = "identity"
    state_backend: str = "none"
    state_context_mode: str = "film"
    state_output_mode: str = "read_and_write"
    post_deq_input: str = "comm"
    post_deq_adapter: str = "identity"
    post_deq_adapter_scale_init: float = -2.0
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
    stateless_kv_output_scale_init: float = -2.0
    state_context_read_norm: str = "none"
    deq_jacobian_probe: bool = False
    deq_jacobian_probe_samples: int = 1
    deq_iteration_trace: bool = False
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


def tensor_cosine_mean_float(a: torch.Tensor, b: torch.Tensor) -> float:
    a_f = a.detach().float().reshape(-1, a.shape[-1])
    b_f = b.detach().float().reshape(-1, b.shape[-1])
    denom = a_f.pow(2).sum(dim=-1).sqrt() * b_f.pow(2).sum(dim=-1).sqrt()
    cos = (a_f * b_f).sum(dim=-1) / denom.clamp_min(1.0e-6)
    return float(cos.mean().cpu())


def tensor_pos_bucket_means(x: torch.Tensor) -> dict:
    if x.ndim < 2:
        return {}
    seq_len = x.shape[1]
    if seq_len <= 0:
        return {
            "first": float("nan"),
            "mid1": float("nan"),
            "mid2": float("nan"),
            "last": float("nan"),
        }
    q = max(1, seq_len // 4)
    buckets = {
        "first": (0, min(q, seq_len)),
        "mid1": (min(q, seq_len), min(2 * q, seq_len)),
        "mid2": (min(2 * q, seq_len), min(3 * q, seq_len)),
        "last": (min(3 * q, seq_len), seq_len),
    }
    out = {}
    for name, (start, end) in buckets.items():
        if end <= start:
            out[name] = float("nan")
        else:
            out[name] = tensor_mean_float(x[:, start:end, ...])
    return out


def add_pos_bucket_stats(stats: dict, prefix: str, x: torch.Tensor) -> None:
    for bucket, value in tensor_pos_bucket_means(x).items():
        stats[f"{prefix}_pos_{bucket}"] = value


def deterministic_probe_vector_like(x: torch.Tensor, sample_idx: int) -> torch.Tensor:
    idx = torch.arange(x.numel(), device=x.device, dtype=torch.float32).reshape(x.shape)
    freq = float(sample_idx + 1)
    v = torch.sin(idx * (12.9898 * freq) + 78.233 * freq)
    v = v.to(dtype=x.dtype)
    return v / v.detach().float().pow(2).mean().sqrt().to(dtype=x.dtype).clamp_min(1.0e-6)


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
        delta = self.out_proj(out)
        self.last_stats = {
            "comm_causal_attn_read_rms": tensor_rms_float(out),
            "comm_causal_attn_delta_rms": tensor_rms_float(delta),
        }
        return z + delta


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

        delta = self.out_proj(out)
        self.last_stats = {
            "comm_linear_attn_read_rms": tensor_rms_float(out),
            "comm_linear_attn_delta_rms": tensor_rms_float(delta),
            "comm_linear_attn_den_mean": tensor_mean_float(denominator),
            "comm_linear_attn_den_min": tensor_min_float(denominator),
        }
        return z + delta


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
        delta = gate * out
        self.last_stats = {
            "comm_gated_linear_read_rms": tensor_rms_float(out),
            "comm_gated_linear_delta_rms": tensor_rms_float(delta),
            "comm_gated_linear_gate_mean": tensor_mean_float(gate),
            "comm_gated_linear_gate_std": tensor_std_float(gate),
            "comm_gated_linear_den_mean": tensor_mean_float(denominator),
            "comm_gated_linear_den_min": tensor_min_float(denominator),
        }
        return self.out_norm(z + delta)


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
        delta = self.out_proj(out)
        self.last_stats = {
            "comm_retention_decay_mean": tensor_mean_float(decay),
            "comm_retention_decay_min": tensor_min_float(decay),
            "comm_retention_decay_max": tensor_max_float(decay),
            "comm_retention_read_rms": tensor_rms_float(out),
            "comm_retention_delta_rms": tensor_rms_float(delta),
            "comm_retention_key_mass_mean": tensor_mean_float(key_mass),
            "comm_retention_key_mass_min": tensor_min_float(key_mass),
        }
        return self.out_norm(z + delta)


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
        if getattr(self, "collect_stats", False):
            self.last_stats = {
                "rwkv_token_mix_value_rms": tensor_rms_float(value),
                "rwkv_token_mix_delta_rms": tensor_rms_float(scale * out),
                "rwkv_token_mix_output_scale": tensor_mean_float(scale),
            }
        else:
            self.last_stats = {}
        return z_comm



class StatelessKVReadCommunication(nn.Module):
    """
    Stateless intra-DEQ selective KV read.

    This mirrors the signal semantics of SelectiveKVStateBackend without owning
    persistent state. It gives f_theta a causal block-local KV read compatible
    with the post-DEQ backend while keeping state_in/state_out exclusively in
    --state-backend.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.dynamic_decay = cfg.selective_kv_dynamic_decay
        self.write_gate = cfg.selective_kv_write_gate
        self.decay_mode = cfg.selective_kv_decay_mode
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
        self.base_decay_logit = nn.Parameter(torch.full((d,), cfg.selective_kv_decay_init))
        self.decay_min = float(cfg.selective_kv_decay_min)
        self.decay_max = float(cfg.selective_kv_decay_max)
        self.receptance_logit_scale = float(cfg.selective_kv_receptance_logit_scale)
        self.receptance_logit_bias = float(cfg.selective_kv_receptance_logit_bias)
        if not 0.0 <= self.decay_min < self.decay_max <= 1.0:
            raise ValueError(
                "stateless KV decay range must satisfy "
                f"0 <= min < max <= 1, got min={self.decay_min} max={self.decay_max}"
            )
        if self.receptance_logit_scale <= 0.0:
            raise ValueError(
                "selective_kv_receptance_logit_scale must be positive, "
                f"got {self.receptance_logit_scale}"
            )
        if self.decay_mode == "logit_mod":
            nn.init.zeros_(self.decay_proj.weight)
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.stateless_kv_output_scale_init))
        self.scan_impl = cfg.scan_impl
        self.scan_chunk_size = cfg.scan_chunk_size
        self.last_stats = {}

    def _shift_right(self, x: torch.Tensor) -> torch.Tensor:
        x_prev = torch.zeros_like(x)
        if x.shape[1] > 1:
            x_prev[:, 1:, :] = x[:, :-1, :]
        return x_prev

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        z_prev = self._shift_right(zn)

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

        kv_write = k * v
        k_write = k
        kv_seq, k_seq, _, _ = run_selective_kv_scan(
            a,
            kv_write,
            k_write,
            state_kv=None,
            state_k=None,
            impl=self.scan_impl,
            chunk_size=self.scan_chunk_size,
        )
        read = r * kv_seq / k_seq.abs().clamp_min(1.0e-6)
        projected = self.out_proj(read)
        scale = torch.sigmoid(self.output_scale_logit)
        delta = scale * projected
        if getattr(self, "collect_stats", False):
            decay_low_margin = max((self.decay_max - self.decay_min) * 0.01, 1.0e-4)
            decay_high_margin = decay_low_margin
            self.last_stats = {
                "comm_stateless_kv_decay_mean": tensor_mean_float(a),
                "comm_stateless_kv_decay_min": tensor_min_float(a),
                "comm_stateless_kv_decay_max": tensor_max_float(a),
                "comm_stateless_kv_decay_std": tensor_std_float(a),
                "comm_stateless_kv_decay_low_frac": tensor_mean_float(
                    (a <= self.decay_min + decay_low_margin).float()
                ),
                "comm_stateless_kv_decay_high_frac": tensor_mean_float(
                    (a >= self.decay_max - decay_high_margin).float()
                ),
                "comm_stateless_kv_write_mean": tensor_mean_float(k),
                "comm_stateless_kv_write_std": tensor_std_float(k),
                "comm_stateless_kv_write_max": tensor_max_float(k),
                "comm_stateless_kv_value_rms": tensor_rms_float(v),
                "comm_stateless_kv_read_rms": tensor_rms_float(read),
                "comm_stateless_kv_projected_rms": tensor_rms_float(projected),
                "comm_stateless_kv_delta_rms": tensor_rms_float(delta),
                "comm_stateless_kv_receptance_mean": tensor_mean_float(r),
                "comm_stateless_kv_receptance_std": tensor_std_float(r),
                "comm_stateless_kv_receptance_high_frac": tensor_mean_float((r > 0.95).float()),
                "comm_stateless_kv_receptance_very_high_frac": tensor_mean_float((r > 0.99).float()),
                "comm_stateless_kv_k_mass_mean": tensor_mean_float(k_seq),
                "comm_stateless_kv_k_mass_max": tensor_max_float(k_seq),
                "comm_stateless_kv_output_scale": tensor_mean_float(scale),
            }
            add_pos_bucket_stats(self.last_stats, "comm_stateless_kv_decay_mean", a)
            add_pos_bucket_stats(
                self.last_stats,
                "comm_stateless_kv_decay_low_frac",
                (a <= self.decay_min + decay_low_margin).float(),
            )
            add_pos_bucket_stats(
                self.last_stats,
                "comm_stateless_kv_decay_high_frac",
                (a >= self.decay_max - decay_high_margin).float(),
            )
            add_pos_bucket_stats(self.last_stats, "comm_stateless_kv_write_mean", k)
            add_pos_bucket_stats(self.last_stats, "comm_stateless_kv_receptance_mean", r)
            add_pos_bucket_stats(
                self.last_stats,
                "comm_stateless_kv_receptance_high_frac",
                (r > 0.95).float(),
            )
            add_pos_bucket_stats(self.last_stats, "comm_stateless_kv_k_mass_mean", k_seq)
        else:
            self.last_stats = {}
        return self.out_norm(z + delta)


class PredictiveKVMixCommunication(nn.Module):
    """
    Stateless predictive intra-DEQ communication.

    This keeps the backend out of the fixed-point loop while giving f_theta a
    stronger communication operator than a pure block KV read:
    - local token mix reads token t/t-1.
    - causal KV read summarizes 0..t inside the block.
    - branch gates choose how much local/read signal to inject.

    It owns no persistent state and exports no state.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.dynamic_decay = cfg.selective_kv_dynamic_decay
        self.write_gate = cfg.selective_kv_write_gate
        self.decay_mode = cfg.selective_kv_decay_mode
        self.norm = RMSNorm(d)

        self.time_mix_local = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.local_value = nn.Linear(d, d, bias=False)

        self.time_mix_k = nn.Parameter(torch.linspace(0.0, 1.0, d).view(1, 1, d))
        self.time_mix_v = nn.Parameter(torch.linspace(1.0, 0.0, d).view(1, 1, d))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.time_mix_a = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.receptance = nn.Linear(d, d, bias=False)
        self.decay_proj = nn.Linear(d, d, bias=False)

        self.branch_gate = nn.Linear(d, 2 * d, bias=True)
        nn.init.zeros_(self.branch_gate.weight)
        nn.init.zeros_(self.branch_gate.bias)

        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.base_decay_logit = nn.Parameter(torch.full((d,), cfg.selective_kv_decay_init))
        self.decay_min = float(cfg.selective_kv_decay_min)
        self.decay_max = float(cfg.selective_kv_decay_max)
        self.receptance_logit_scale = float(cfg.selective_kv_receptance_logit_scale)
        self.receptance_logit_bias = float(cfg.selective_kv_receptance_logit_bias)
        if not 0.0 <= self.decay_min < self.decay_max <= 1.0:
            raise ValueError(
                "predictive KV mix decay range must satisfy "
                f"0 <= min < max <= 1, got min={self.decay_min} max={self.decay_max}"
            )
        if self.receptance_logit_scale <= 0.0:
            raise ValueError(
                "selective_kv_receptance_logit_scale must be positive, "
                f"got {self.receptance_logit_scale}"
            )
        if self.decay_mode == "logit_mod":
            nn.init.zeros_(self.decay_proj.weight)
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.stateless_kv_output_scale_init))
        self.scan_impl = cfg.scan_impl
        self.scan_chunk_size = cfg.scan_chunk_size
        self.last_stats = {}

    def _shift_right(self, x: torch.Tensor) -> torch.Tensor:
        x_prev = torch.zeros_like(x)
        if x.shape[1] > 1:
            x_prev[:, 1:, :] = x[:, :-1, :]
        return x_prev

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        z_prev = self._shift_right(zn)

        x_local = zn * self.time_mix_local + z_prev * (1.0 - self.time_mix_local)
        local = torch.tanh(self.local_value(x_local))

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

        kv_write = k * v
        kv_seq, k_seq, _, _ = run_selective_kv_scan(
            a,
            kv_write,
            k,
            state_kv=None,
            state_k=None,
            impl=self.scan_impl,
            chunk_size=self.scan_chunk_size,
        )
        read = r * kv_seq / k_seq.abs().clamp_min(1.0e-6)

        gate_local_logits, gate_read_logits = self.branch_gate(zn).chunk(2, dim=-1)
        gate_local = torch.sigmoid(gate_local_logits)
        gate_read = torch.sigmoid(gate_read_logits)
        mixed = gate_local * local + gate_read * read

        projected = self.out_proj(mixed)
        scale = torch.sigmoid(self.output_scale_logit)
        delta = scale * projected
        if getattr(self, "collect_stats", False):
            decay_low_margin = max((self.decay_max - self.decay_min) * 0.01, 1.0e-4)
            decay_high_margin = decay_low_margin
            delta_rms = tensor_rms_float(delta)
            self.last_stats = {
                "comm_predictive_kv_decay_mean": tensor_mean_float(a),
                "comm_predictive_kv_decay_min": tensor_min_float(a),
                "comm_predictive_kv_decay_max": tensor_max_float(a),
                "comm_predictive_kv_decay_std": tensor_std_float(a),
                "comm_predictive_kv_decay_low_frac": tensor_mean_float(
                    (a <= self.decay_min + decay_low_margin).float()
                ),
                "comm_predictive_kv_decay_high_frac": tensor_mean_float(
                    (a >= self.decay_max - decay_high_margin).float()
                ),
                "comm_predictive_kv_write_mean": tensor_mean_float(k),
                "comm_predictive_kv_write_std": tensor_std_float(k),
                "comm_predictive_kv_write_max": tensor_max_float(k),
                "comm_predictive_kv_value_rms": tensor_rms_float(v),
                "comm_predictive_kv_local_rms": tensor_rms_float(local),
                "comm_predictive_kv_read_rms": tensor_rms_float(read),
                "comm_predictive_kv_mixed_rms": tensor_rms_float(mixed),
                "comm_predictive_kv_projected_rms": tensor_rms_float(projected),
                "comm_predictive_kv_delta_rms": delta_rms,
                "comm_predictive_kv_delta_to_z": delta_rms
                / max(1.0e-6, tensor_rms_float(z)),
                "comm_predictive_kv_gate_local_mean": tensor_mean_float(gate_local),
                "comm_predictive_kv_gate_local_std": tensor_std_float(gate_local),
                "comm_predictive_kv_gate_read_mean": tensor_mean_float(gate_read),
                "comm_predictive_kv_gate_read_std": tensor_std_float(gate_read),
                "comm_predictive_kv_receptance_mean": tensor_mean_float(r),
                "comm_predictive_kv_receptance_std": tensor_std_float(r),
                "comm_predictive_kv_receptance_high_frac": tensor_mean_float((r > 0.95).float()),
                "comm_predictive_kv_receptance_very_high_frac": tensor_mean_float((r > 0.99).float()),
                "comm_predictive_kv_k_mass_mean": tensor_mean_float(k_seq),
                "comm_predictive_kv_k_mass_max": tensor_max_float(k_seq),
                "comm_predictive_kv_output_scale": tensor_mean_float(scale),
            }
            add_pos_bucket_stats(self.last_stats, "comm_predictive_kv_decay_mean", a)
            add_pos_bucket_stats(
                self.last_stats,
                "comm_predictive_kv_decay_low_frac",
                (a <= self.decay_min + decay_low_margin).float(),
            )
            add_pos_bucket_stats(self.last_stats, "comm_predictive_kv_write_mean", k)
            add_pos_bucket_stats(self.last_stats, "comm_predictive_kv_receptance_mean", r)
            add_pos_bucket_stats(self.last_stats, "comm_predictive_kv_k_mass_mean", k_seq)
        else:
            self.last_stats = {}
        return self.out_norm(z + delta)


class CoreKVReadout(StatelessKVReadCommunication):
    """
    Read-only causal KV readout inside f_theta.

    This intentionally mirrors the current-block normalized KV read that makes
    the post-DEQ backend useful, but it owns no persistent state and performs no
    state write. Its job is to make z_next more predictive before the backend.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.output_scale_logit = nn.Parameter(
            torch.tensor(cfg.deq_core_kv_readout_scale_init)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = super().forward(z)
        if getattr(self, "collect_stats", False):
            self.last_stats = {
                key.replace("comm_stateless_kv_", "deq_core_kv_readout_"): value
                for key, value in self.last_stats.items()
            }
        else:
            self.last_stats = {}
        return out


class BackendKVPostDEQAdapter(nn.Module):
    """
    Backend-facing post-DEQ adapter.

    This is intentionally not the intra-DEQ --comm operator. Its job is to
    prepare the solved fixed point for the persistent KV backend: normalize the
    final z*, expose a small local boundary cue, and apply a bounded gated
    residual before the backend computes its read/write state.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.norm = RMSNorm(d)
        self.time_mix = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.value = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.post_deq_adapter_scale_init))
        self.last_stats = {}

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        z_prev = torch.zeros_like(zn)
        if zn.shape[1] > 1:
            z_prev[:, 1:, :] = zn[:, :-1, :]
        x = zn * self.time_mix + z_prev * (1.0 - self.time_mix)
        value = torch.tanh(self.value(x))
        gate = torch.sigmoid(self.gate(x))
        adapted = gate * value
        projected = self.out_proj(adapted)
        scale = torch.sigmoid(self.output_scale_logit)
        delta = scale * projected
        if getattr(self, "collect_stats", False):
            delta_rms = tensor_rms_float(delta)
            self.last_stats = {
                "post_deq_adapter_value_rms": tensor_rms_float(value),
                "post_deq_adapter_gate_mean": tensor_mean_float(gate),
                "post_deq_adapter_gate_std": tensor_std_float(gate),
                "post_deq_adapter_projected_rms": tensor_rms_float(projected),
                "post_deq_adapter_delta_rms": delta_rms,
                "post_deq_adapter_delta_to_z_star": delta_rms
                / max(1.0e-6, tensor_rms_float(z)),
                "post_deq_adapter_output_scale": tensor_mean_float(scale),
            }
        else:
            self.last_stats = {}
        return self.out_norm(z + delta)


class PredictiveKVPostDEQAdapter(PredictiveKVMixCommunication):
    """
    Backend-facing predictive KV preconditioner.

    It intentionally mirrors the useful causal KV/local-mix structure of
    predictive_kv_mix, but its contract is different: prepare the final z* for
    the post-DEQ state backend, not build z_{i+1} inside the fixed-point loop.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.post_deq_adapter_scale_init))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = super().forward(z)
        if getattr(self, "collect_stats", False):
            self.last_stats = {
                key.replace("comm_predictive_kv_", "post_deq_adapter_predictive_kv_"): value
                for key, value in self.last_stats.items()
            }
        else:
            self.last_stats = {}
        return out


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
        projected = self.out_proj(g * v)
        delta = scale * projected
        self.last_stats = {
            "comm_parallel_scan_value_rms": tensor_rms_float(v),
            "comm_parallel_scan_gate_mean": tensor_mean_float(g),
            "comm_parallel_scan_gate_std": tensor_std_float(g),
            "comm_parallel_scan_projected_rms": tensor_rms_float(projected),
            "comm_parallel_scan_delta_rms": tensor_rms_float(delta),
            "comm_parallel_scan_output_scale": tensor_mean_float(scale),
        }
        return self.out_norm(z + delta)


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

    def read_prev_state_only(
        self,
        z: torch.Tensor,
        state_in: Optional[SequenceState],
    ) -> torch.Tensor:
        """
        Read only the incoming persistent state, without incorporating current
        block writes. This is an eval-only causal audit path: it answers whether
        the historical KV memory is useful by itself when queried/gated from the
        current block representation.
        """
        if state_in is None:
            return z

        zn = self.norm(z)
        if self.use_local_conv:
            conv_in = F.pad(zn.transpose(1, 2), (2, 0))
            zn = zn + self.local_conv(conv_in).transpose(1, 2)
        prev_zn = state_in.prev_zn
        z_prev = self._shift_right(zn, prev_zn)
        xr = zn * self.time_mix_r + z_prev * (1.0 - self.time_mix_r)
        receptance_logits = (
            self.receptance(xr) * self.receptance_logit_scale
            + self.receptance_logit_bias
        )
        r = torch.sigmoid(receptance_logits)

        kv_state = state_tensor_to_bd(
            state_in.kv_state,
            batch=z.shape[0],
            d_model=z.shape[2],
            name="state_backend selective_kv prev_only kv_state",
            device=z.device,
            dtype=z.dtype,
        )
        k_state = state_tensor_to_bd(
            state_in.k_state,
            batch=z.shape[0],
            d_model=z.shape[2],
            name="state_backend selective_kv prev_only k_state",
            device=z.device,
            dtype=z.dtype,
        )
        state_read = kv_state / k_state.abs().clamp_min(1.0e-6)
        out = r * state_read[:, None, :]
        scale = torch.sigmoid(self.output_scale_logit)
        return self.out_norm(z + scale * self.out_proj(out))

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
        if getattr(self, "collect_stats", False):
            state_ratio_rms = tensor_rms_float(
                kv_state / k_state.abs().clamp_min(1.0e-6)
            )
            read_rms = tensor_rms_float(out)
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
                "selective_kv_state_ratio_rms": state_ratio_rms,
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
                "selective_kv_read_raw_rms": read_rms,
                "selective_kv_read_rms": read_rms,
                "selective_kv_read_to_state_ratio": read_rms / max(1.0e-6, state_ratio_rms),
                "selective_kv_output_scale": tensor_mean_float(scale),
            }
        else:
            self.last_stats = {}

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
    if cfg.comm == "stateless_kv_read":
        return StatelessKVReadCommunication(cfg)
    if cfg.comm == "predictive_kv_mix":
        return PredictiveKVMixCommunication(cfg)
    if cfg.comm == "rwkv_time_mix":
        return RWKVTimeMixCommunication(cfg)
    if cfg.comm == "selective_scan":
        return SelectiveScanCommunication(cfg)
    if cfg.comm == "parallel_selective_scan":
        return ParallelSelectiveScanCommunication(cfg)
    raise ValueError(f"unknown comm={cfg.comm}")


def make_post_deq_adapter(cfg):
    if cfg.post_deq_adapter == "identity":
        return nn.Identity()
    if cfg.post_deq_adapter == "backend_kv":
        return BackendKVPostDEQAdapter(cfg)
    if cfg.post_deq_adapter == "predictive_kv":
        return PredictiveKVPostDEQAdapter(cfg)
    raise ValueError(f"unknown post_deq_adapter={cfg.post_deq_adapter}")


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


@dataclass
class PostDEQIO:
    z_for_logits: torch.Tensor
    z_readout: torch.Tensor
    z_readout_input: torch.Tensor
    state_out: Optional[SequenceState]
    readout_active: float
    writer_active: float
    backend_calls: float


def post_deq_readout_and_state_write(
    *,
    communication: nn.Module,
    post_deq_adapter: Optional[nn.Module],
    backend: Optional[nn.Module],
    z_star: torch.Tensor,
    state_in: Optional[SequenceState],
    output_mode: str,
    input_mode: str,
    return_state: bool,
) -> PostDEQIO:
    """
    Apply the post-DEQ readout and optionally export next recurrent state.

    Contract:
    - input_mode selects whether the post-DEQ backend sees z* directly,
      communication(z*), or a dedicated post-DEQ adapter.
    - backend(..., state_in) can produce a readout for logits.
    - backend(..., state_in, return_state=True) also exports state_out.
    - write_only keeps the writer active but bypasses backend readout for logits.
    """
    z_for_logits = z_star
    z_readout = z_star
    z_readout_input = z_star
    state_out = None
    backend_calls = 0.0
    readout_active = 0.0
    writer_active = 0.0
    if backend is None:
        return PostDEQIO(
            z_for_logits=z_for_logits,
            z_readout=z_readout,
            z_readout_input=z_readout_input,
            state_out=state_out,
            readout_active=readout_active,
            writer_active=writer_active,
            backend_calls=backend_calls,
        )

    if input_mode == "comm":
        z_readout_input = communication_forward_block(
            communication,
            z_star,
            state_in=None,
            return_state=False,
        )
    elif input_mode == "z_star":
        z_readout_input = z_star
    elif input_mode == "adapter":
        if post_deq_adapter is None:
            raise ValueError("post_deq_input=adapter requires a post_deq_adapter module")
        z_readout_input = communication_forward_block(
            post_deq_adapter,
            z_star,
            state_in=None,
            return_state=False,
        )
    else:
        raise ValueError(f"unknown post_deq_input={input_mode}")
    backend_calls = 1.0
    if return_state:
        z_readout, state_out = communication_forward_block(
            backend,
            z_readout_input,
            state_in=state_in,
            return_state=True,
        )
        writer_active = float(state_out is not None)
    else:
        z_readout = communication_forward_block(
            backend,
            z_readout_input,
            state_in=state_in,
            return_state=False,
        )

    if output_mode == "read_and_write":
        z_for_logits = z_readout
        readout_active = 1.0
    elif output_mode == "write_only":
        z_for_logits = z_star
    else:
        raise ValueError(f"unknown state_output_mode={output_mode}")
    return PostDEQIO(
        z_for_logits=z_for_logits,
        z_readout=z_readout,
        z_readout_input=z_readout_input,
        state_out=state_out,
        readout_active=readout_active,
        writer_active=writer_active,
        backend_calls=backend_calls,
    )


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
        self.delta_norm = RMSNorm(cfg.d_model)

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
        self.candidate_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        nn.init.zeros_(self.candidate_gate.weight)
        nn.init.constant_(self.candidate_gate.bias, cfg.deq_core_candidate_gate_bias)
        self.step_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        nn.init.zeros_(self.step_gate.weight)
        nn.init.constant_(self.step_gate.bias, cfg.deq_core_step_gate_bias)
        self.delta_scale_logit = nn.Parameter(torch.tensor(cfg.deq_core_delta_scale_init))
        self.state_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.core_kv_readout = CoreKVReadout(cfg)
        branch_rank = max(1, min(int(cfg.deq_core_predictive_branch_rank), cfg.d_model))
        self.predictive_branch_norm = RMSNorm(cfg.d_model)
        self.predictive_branch_down = nn.Linear(cfg.d_model, branch_rank, bias=False)
        self.predictive_branch_up = nn.Linear(branch_rank, cfg.d_model, bias=False)
        self.predictive_branch_scale_logit = nn.Parameter(
            torch.tensor(cfg.deq_core_predictive_branch_scale_init)
        )
        kernel_size = max(1, int(cfg.deq_core_predictive_kernel_size))
        self.predictive_conv_kernel_size = kernel_size
        self.predictive_conv_norm = RMSNorm(cfg.d_model)
        self.predictive_conv = nn.Conv1d(
            cfg.d_model,
            cfg.d_model,
            kernel_size=kernel_size,
            groups=cfg.d_model,
            bias=False,
        )
        self.predictive_conv_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.predictive_conv_scale_logit = nn.Parameter(
            torch.tensor(cfg.deq_core_predictive_scale_init)
        )

    def apply_predictive_conv(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.deq_core_predictive_conv:
            return h, torch.zeros_like(h)
        hn = self.predictive_conv_norm(h)
        conv_in = hn.transpose(1, 2)
        if self.predictive_conv_kernel_size > 1:
            conv_in = F.pad(conv_in, (self.predictive_conv_kernel_size - 1, 0))
        conv = self.predictive_conv(conv_in).transpose(1, 2)
        delta = torch.sigmoid(self.predictive_conv_scale_logit) * self.predictive_conv_proj(
            F.silu(conv)
        )
        return h + delta, delta

    def apply_core_kv_readout(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.deq_core_kv_readout:
            return h, torch.zeros_like(h)
        out = self.core_kv_readout(h)
        return out, out - h

    def build_candidate(
        self,
        h: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if self.cfg.deq_core_scaled_delta:
            mlp_input = self.delta_norm(h)
            delta_scale = torch.sigmoid(self.delta_scale_logit)
        else:
            mlp_input = h
            delta_scale = torch.ones((), device=h.device, dtype=h.dtype)
        mlp_out = self.mlp(mlp_input)
        if self.cfg.deq_core_candidate_gate:
            gate = torch.sigmoid(self.candidate_gate(h))
            candidate_input = h + delta_scale * gate * mlp_out
        else:
            gate = torch.ones_like(h)
            candidate_input = h + delta_scale * mlp_out
        if self.cfg.deq_core_predictive_branch:
            branch_scale = torch.sigmoid(self.predictive_branch_scale_logit)
            branch_delta = branch_scale * self.predictive_branch_up(
                F.silu(self.predictive_branch_down(self.predictive_branch_norm(h)))
            )
            candidate_input = candidate_input + branch_delta
        else:
            branch_scale = torch.zeros((), device=h.device, dtype=h.dtype)
            branch_delta = torch.zeros_like(h)
        return self.out_norm(candidate_input), gate, mlp_out, delta_scale, branch_delta, branch_scale

    def build_step_gate(self, h: torch.Tensor) -> torch.Tensor:
        if not self.cfg.deq_core_step_gate:
            return torch.ones_like(h)
        return torch.sigmoid(self.step_gate(h))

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
                z_mod, x_mod, shift = self.state_mod(
                    self.norm_state(state_context)
                ).chunk(3, dim=-1)
                z_gain = 1.0 + 0.1 * torch.tanh(z_mod)
                x_gain = 1.0 + 0.1 * torch.tanh(x_mod)
                h = z_gain * z_part + x_gain * x_part + 0.1 * torch.tanh(shift)
            else:
                raise ValueError(f"unknown state_context_mode={self.cfg.state_context_mode}")
        else:
            h = z_part + x_part
        h, _ = self.apply_core_kv_readout(h)
        h, _ = self.apply_predictive_conv(h)
        candidate, _, _, _, _, _ = self.build_candidate(h)
        step_gate = self.build_step_gate(h)

        # beta amortigua la actualización del punto fijo.
        return z + self.cfg.deq_beta * step_gate * (candidate - z)


class CleanDEQModel(nn.Module):
    def __init__(self, cfg: CleanDEQConfig):
        super().__init__()
        self.cfg = cfg

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.deq_core = CleanDEQCore(cfg)
        self.post_deq_adapter = make_post_deq_adapter(cfg)
        self.external_state_backend = make_external_state_backend(
            cfg,
            self.deq_core.communication,
        )

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if get_deq is not None and cfg.deq_iters > 0:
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
        state_in: Optional[SequenceState] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        z0 = build_deq_warm_start(
            x_b=x_b,
            z_prev=z_prev,
            mode=deq_warm_mode,
            shift=warm_shift,
        )
        if self.cfg.deq_iters <= 0:
            return x_b, z0, {
                "abs_lowest": float("nan"),
                "rel_lowest": float("nan"),
                "nstep": 0,
                "bypass_active": 1.0,
            }

        def fixed_point_fn(z: torch.Tensor) -> torch.Tensor:
            return self.deq_core(
                z,
                x_b,
                state_context=state_context,
            )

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
                "bypass_active": 0.0,
            }

        return z_star, z0, info

    def collect_iteration_trace(
        self,
        *,
        z0: torch.Tensor,
        x_b: torch.Tensor,
        state_context: Optional[torch.Tensor],
    ) -> dict:
        with torch.no_grad():
            z = z0.detach()
            abs_vals = []
            rel_vals = []
            for _ in range(max(1, int(self.cfg.deq_iters))):
                z_next = self.deq_core(z, x_b.detach(), state_context=state_context)
                diff = z_next - z
                abs_err = diff.float().pow(2).mean().sqrt()
                rel_err = abs_err / z_next.float().pow(2).mean().sqrt().clamp_min(1.0e-6)
                abs_vals.append(float(abs_err.cpu()))
                rel_vals.append(float(rel_err.cpu()))
                z = z_next

        if not abs_vals:
            return {}
        decreases = [
            1.0 if abs_vals[i + 1] <= abs_vals[i] else 0.0
            for i in range(len(abs_vals) - 1)
        ]
        increases = [
            1.0 if abs_vals[i + 1] > abs_vals[i] else 0.0
            for i in range(len(abs_vals) - 1)
        ]
        first_abs = abs_vals[0]
        last_abs = abs_vals[-1]
        first_rel = rel_vals[0]
        last_rel = rel_vals[-1]
        return {
            "deq_trace_first_abs": first_abs,
            "deq_trace_last_abs": last_abs,
            "deq_trace_min_abs": min(abs_vals),
            "deq_trace_max_abs": max(abs_vals),
            "deq_trace_last_over_first": last_abs / max(first_abs, 1.0e-12),
            "deq_trace_monotonic_frac": sum(decreases) / max(1, len(decreases)),
            "deq_trace_growth_frac": sum(increases) / max(1, len(increases)),
            "deq_trace_first_rel": first_rel,
            "deq_trace_last_rel": last_rel,
        }

    def collect_jacobian_probe(
        self,
        *,
        z_star: torch.Tensor,
        x_b: torch.Tensor,
        state_context: Optional[torch.Tensor],
    ) -> dict:
        samples = max(1, int(self.cfg.deq_jacobian_probe_samples))
        ratios = []
        with torch.enable_grad():
            z_base = z_star.detach().requires_grad_(True)
            x_detached = x_b.detach()
            state_context_detached = (
                state_context.detach() if state_context is not None else None
            )

            def fn(z_in: torch.Tensor) -> torch.Tensor:
                return self.deq_core(
                    z_in,
                    x_detached,
                    state_context=state_context_detached,
                )

            for sample_idx in range(samples):
                v = deterministic_probe_vector_like(z_base, sample_idx)
                _, jv = torch.autograd.functional.jvp(
                    fn,
                    (z_base,),
                    (v,),
                    create_graph=False,
                    strict=False,
                )
                v_rms = v.detach().float().pow(2).mean().sqrt().clamp_min(1.0e-6)
                jv_rms = jv.detach().float().pow(2).mean().sqrt()
                ratios.append(float((jv_rms / v_rms).cpu()))

        if not ratios:
            return {}
        return {
            "deq_jvp_ratio_mean": sum(ratios) / len(ratios),
            "deq_jvp_ratio_max": max(ratios),
            "deq_jvp_ratio_min": min(ratios),
            "deq_jvp_samples": float(len(ratios)),
        }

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
        collect_stats: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[SequenceState], dict]:
        if hasattr(self.deq_core.communication, "collect_stats"):
            self.deq_core.communication.collect_stats = collect_stats
        else:
            setattr(self.deq_core.communication, "collect_stats", collect_stats)
        if hasattr(self.deq_core.core_kv_readout, "collect_stats"):
            self.deq_core.core_kv_readout.collect_stats = collect_stats
        else:
            setattr(self.deq_core.core_kv_readout, "collect_stats", collect_stats)
        if self.external_state_backend is not None:
            if hasattr(self.external_state_backend, "collect_stats"):
                self.external_state_backend.collect_stats = collect_stats
            else:
                setattr(self.external_state_backend, "collect_stats", collect_stats)
        if hasattr(self.post_deq_adapter, "collect_stats"):
            self.post_deq_adapter.collect_stats = collect_stats
        else:
            setattr(self.post_deq_adapter, "collect_stats", collect_stats)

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
            state_in=state_in,
        )

        post_deq = post_deq_readout_and_state_write(
            communication=self.deq_core.communication,
            post_deq_adapter=self.post_deq_adapter,
            backend=self.external_state_backend,
            z_star=z_star,
            state_in=state_in,
            output_mode=self.cfg.state_output_mode,
            input_mode=self.cfg.post_deq_input,
            return_state=return_state,
        )
        z_for_logits = post_deq.z_for_logits
        z_readout = post_deq.z_readout
        z_readout_input = post_deq.z_readout_input
        state_out = post_deq.state_out

        logits = self.lm_head(self.final_norm(z_for_logits))

        if not collect_stats:
            return logits, z_star, state_out, {}

        with torch.no_grad():
            f_z = self.deq_core(
                z_star,
                x_b,
                state_context=state_context,
            )
            residual = f_z - z_star
            z_comm_only_audit = communication_forward_block(
                self.deq_core.communication,
                z_star,
                state_in=None,
                return_state=False,
            )
            zn_audit = self.deq_core.norm_z(z_comm_only_audit)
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
            h_pre_core_kv_readout_audit = h_audit
            h_audit, core_kv_readout_delta_audit = self.deq_core.apply_core_kv_readout(h_audit)
            h_pre_predictive_audit = h_audit
            h_audit, predictive_conv_delta_audit = self.deq_core.apply_predictive_conv(h_audit)
            (
                candidate_audit,
                candidate_gate_audit,
                candidate_mlp_audit,
                delta_scale_audit,
                predictive_branch_delta_audit,
                predictive_branch_scale_audit,
            ) = self.deq_core.build_candidate(h_audit)
            step_gate_audit = self.deq_core.build_step_gate(h_audit)

        z_star_rms = rms_float(z_star)
        deq_comm_delta_rms = rms_float(z_comm_only_audit - z_star)
        post_adapter_delta_rms = (
            rms_float(z_readout_input - z_star)
            if self.external_state_backend is not None
            else 0.0
        )
        post_backend_delta_rms = (
            rms_float(z_readout - z_readout_input)
            if self.external_state_backend is not None
            else 0.0
        )
        post_comm_rms = (
            rms_float(z_readout_input) if self.external_state_backend is not None else 0.0
        )
        post_readout_delta_to_z_rms = (
            rms_float(z_readout - z_star)
            if self.external_state_backend is not None
            else 0.0
        )
        state_context_rms = rms_float(state_context) if state_context is not None else 0.0
        deq_residual_rms = rms_float(residual)
        candidate_delta_audit = candidate_audit - z_star
        candidate_delta_rms = rms_float(candidate_delta_audit)
        f_z_delta_rms = rms_float(f_z - z_star)
        z_star_x_cosine = tensor_cosine_mean_float(z_star, x_b)
        z_star_comm_cosine = tensor_cosine_mean_float(z_star, z_comm_only_audit)
        z_star_candidate_cosine = tensor_cosine_mean_float(z_star, candidate_audit)
        candidate_x_cosine = tensor_cosine_mean_float(candidate_audit, x_b)
        residual_candidate_delta_cosine = tensor_cosine_mean_float(
            residual,
            candidate_delta_audit,
        )

        stats = {
            "deq_abs_lowest": to_float(deq_info.get("abs_lowest")),
            "deq_rel_lowest": to_float(deq_info.get("rel_lowest")),
            "deq_nstep": to_float(deq_info.get("nstep")),
            "deq_bypass_active": to_float(deq_info.get("bypass_active", 0.0)),
            "deq_residual_rms": deq_residual_rms,
            "deq_residual_to_z_star": safe_ratio(deq_residual_rms, rms_float(z_star)),
            "deq_residual_to_candidate_delta": safe_ratio(
                deq_residual_rms,
                candidate_delta_rms,
            ),
            "deq_residual_candidate_delta_cosine": residual_candidate_delta_cosine,
            "z0_rms": rms_float(z0),
            "z_star_rms": z_star_rms,
            "x_rms": rms_float(x_b),
            "z_star_x_cosine": z_star_x_cosine,
            "z_star_comm_cosine": z_star_comm_cosine,
            "z_star_candidate_cosine": z_star_candidate_cosine,
            "candidate_x_cosine": candidate_x_cosine,
            "path_embed_rms": rms_float(x_b),
            "path_state_raw_context_rms": (
                rms_float(state_context_raw) if state_context_raw is not None else 0.0
            ),
            "path_state_scaled_context_rms": state_context_rms,
            "path_deq_comm_rms": rms_float(z_comm_only_audit),
            "path_deq_comm_delta_rms": deq_comm_delta_rms,
            "path_deq_comm_delta_to_z_star": safe_ratio(deq_comm_delta_rms, z_star_rms),
            "path_deq_z_part_rms": rms_float(z_part_audit),
            "path_deq_x_part_rms": rms_float(x_part_audit),
            "path_state_injection_rms": state_injection_rms,
            "path_state_injection_to_h": safe_ratio(state_injection_rms, rms_float(h_audit)),
            "path_state_context_to_z_star": safe_ratio(state_context_rms, z_star_rms),
            "path_deq_h_rms": rms_float(h_audit),
            "path_deq_h_pre_core_kv_readout_rms": rms_float(h_pre_core_kv_readout_audit),
            "path_deq_core_kv_readout_active": float(self.cfg.deq_core_kv_readout),
            "path_deq_core_kv_readout_delta_rms": rms_float(core_kv_readout_delta_audit),
            "path_deq_core_kv_readout_delta_to_h": safe_ratio(
                rms_float(core_kv_readout_delta_audit),
                rms_float(h_pre_core_kv_readout_audit),
            ),
            "path_deq_core_kv_readout_scale": tensor_mean_float(
                torch.sigmoid(self.deq_core.core_kv_readout.output_scale_logit)
            ),
            "path_deq_h_pre_predictive_rms": rms_float(h_pre_predictive_audit),
            "path_deq_predictive_conv_active": float(self.cfg.deq_core_predictive_conv),
            "path_deq_predictive_conv_delta_rms": rms_float(predictive_conv_delta_audit),
            "path_deq_predictive_conv_delta_to_h": safe_ratio(
                rms_float(predictive_conv_delta_audit),
                rms_float(h_pre_predictive_audit),
            ),
            "path_deq_predictive_conv_scale": tensor_mean_float(
                torch.sigmoid(self.deq_core.predictive_conv_scale_logit)
            ),
            "path_deq_candidate_gate_active": float(self.cfg.deq_core_candidate_gate),
            "path_deq_candidate_gate_mean": tensor_mean_float(candidate_gate_audit),
            "path_deq_candidate_gate_std": tensor_std_float(candidate_gate_audit),
            "path_deq_scaled_delta_active": float(self.cfg.deq_core_scaled_delta),
            "path_deq_delta_scale": tensor_mean_float(delta_scale_audit),
            "path_deq_predictive_branch_active": float(
                self.cfg.deq_core_predictive_branch
            ),
            "path_deq_predictive_branch_delta_rms": rms_float(
                predictive_branch_delta_audit
            ),
            "path_deq_predictive_branch_delta_to_h": safe_ratio(
                rms_float(predictive_branch_delta_audit),
                rms_float(h_audit),
            ),
            "path_deq_predictive_branch_scale": tensor_mean_float(
                predictive_branch_scale_audit
            ),
            "path_deq_step_gate_active": float(self.cfg.deq_core_step_gate),
            "path_deq_step_gate_mean": tensor_mean_float(step_gate_audit),
            "path_deq_step_gate_std": tensor_std_float(step_gate_audit),
            "path_deq_mlp_rms": rms_float(candidate_mlp_audit),
            "path_deq_gated_mlp_rms": rms_float(candidate_gate_audit * candidate_mlp_audit),
            "path_deq_candidate_rms": rms_float(candidate_audit),
            "path_deq_candidate_delta_rms": candidate_delta_rms,
            "path_deq_candidate_delta_to_z_star": safe_ratio(
                candidate_delta_rms,
                z_star_rms,
            ),
            "path_deq_f_z_delta_rms": f_z_delta_rms,
            "path_post_comm_rms": post_comm_rms,
            "path_post_adapter_input_rms": post_comm_rms,
            "path_post_adapter_delta_rms": post_adapter_delta_rms,
            "path_post_adapter_delta_to_z_star": safe_ratio(
                post_adapter_delta_rms,
                z_star_rms,
            ),
            "path_post_backend_out_rms": rms_float(z_readout),
            "path_post_backend_delta_rms": post_backend_delta_rms,
            "path_post_backend_delta_to_z_star": safe_ratio(post_backend_delta_rms, z_star_rms),
            "path_post_backend_delta_to_comm": safe_ratio(post_backend_delta_rms, post_comm_rms),
            "path_post_deq_readout_input_rms": post_comm_rms,
            "path_post_deq_readout_out_rms": rms_float(z_readout),
            "path_post_deq_readout_delta_rms": post_backend_delta_rms,
            "path_post_deq_readout_delta_to_z_star": safe_ratio(post_backend_delta_rms, z_star_rms),
            "path_post_deq_readout_delta_to_input": safe_ratio(post_backend_delta_rms, post_comm_rms),
            "path_post_deq_readout_total_delta_to_z_star": safe_ratio(
                post_readout_delta_to_z_rms,
                z_star_rms,
            ),
            "path_logits_input_rms": rms_float(z_for_logits),
            "path_logits_backend_bypass_delta_rms": rms_float(z_for_logits - z_readout),
            "path_logits_rms": rms_float(logits),
            "contract_state_context_adapter_rms": (
                state_context_rms
            ),
            "contract_recurrent_readout_delta_rms": post_backend_delta_rms,
            "contract_post_deq_readout_delta_rms": post_backend_delta_rms,
            "contract_post_deq_readout_active": post_deq.readout_active,
            "contract_readout_delta_to_z_star": safe_ratio(post_backend_delta_rms, z_star_rms),
            "contract_readout_delta_to_comm_delta": safe_ratio(
                post_backend_delta_rms,
                deq_comm_delta_rms,
            ),
            "contract_state_writer_active": post_deq.writer_active,
            "contract_state_writer_backend_calls": post_deq.backend_calls,
            "state_context_rms": state_context_rms,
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
            "state_backend_calls_per_forward": post_deq.backend_calls,
        }
        communication = self.deq_core.communication
        if hasattr(communication, "last_stats"):
            stats.update(getattr(communication, "last_stats"))
        core_kv_readout = self.deq_core.core_kv_readout
        if hasattr(core_kv_readout, "last_stats"):
            stats.update(getattr(core_kv_readout, "last_stats"))
        backend = self.external_state_backend
        if backend is not None and hasattr(backend, "last_stats"):
            stats.update(getattr(backend, "last_stats"))
        post_adapter = self.post_deq_adapter
        if hasattr(post_adapter, "last_stats"):
            stats.update(getattr(post_adapter, "last_stats"))
        if self.cfg.deq_iteration_trace:
            stats.update(
                self.collect_iteration_trace(
                    z0=z0,
                    x_b=x_b,
                    state_context=state_context,
                )
            )
        if self.cfg.deq_jacobian_probe:
            stats.update(
                self.collect_jacobian_probe(
                    z_star=z_star,
                    x_b=x_b,
                    state_context=state_context,
                )
            )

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


def zero_like_sequence_state(state: SequenceState) -> SequenceState:
    return SequenceState(
        kv_state=torch.zeros_like(state.kv_state),
        k_state=torch.zeros_like(state.k_state),
        prev_zn=torch.zeros_like(state.prev_zn),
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


def safe_ratio(num: float, den: float, eps: float = 1.0e-8) -> float:
    if not math.isfinite(num) or not math.isfinite(den):
        return float("nan")
    if abs(den) < eps:
        return float("nan")
    return num / den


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
def next_token_prediction_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    """
    Interpretable next-token predictability diagnostics.

    Loss remains the primary language-model metric. These fields answer whether
    the target token is becoming the winning candidate or at least moving into
    the model's shortlist.
    """
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    target_logits = flat_logits.gather(1, flat_targets[:, None]).squeeze(1)
    topk = torch.topk(flat_logits, k=min(10, flat_logits.shape[-1]), dim=-1).indices
    target_in_top = topk.eq(flat_targets[:, None])
    target_prob = torch.softmax(flat_logits, dim=-1).gather(
        1,
        flat_targets[:, None],
    ).squeeze(1)
    # Rank is 1 for argmax. Ties are counted conservatively as same-or-better.
    target_rank = (flat_logits > target_logits[:, None]).sum(dim=-1).float() + 1.0
    return {
        "top1": target_in_top[:, :1].any(dim=1).float().mean(),
        "top5": target_in_top[:, : min(5, topk.shape[1])].any(dim=1).float().mean(),
        "top10": target_in_top.any(dim=1).float().mean(),
        "target_prob": target_prob.mean(),
        "target_rank": target_rank.mean(),
    }


def add_prediction_metrics(audit: dict, prefix: str, totals: dict, count: int) -> None:
    if count <= 0:
        return
    for name, value in totals.items():
        audit[f"{prefix}_{name}"] = float((value / count).cpu())


@torch.no_grad()
def export_sequence_state(
    model: CleanDEQModel,
    z_star: torch.Tensor,
    state_in: Optional[SequenceState],
) -> Optional[SequenceState]:
    post_deq = post_deq_readout_and_state_write(
        communication=model.deq_core.communication,
        post_deq_adapter=model.post_deq_adapter,
        backend=model.external_state_backend,
        z_star=z_star.detach(),
        state_in=state_in,
        output_mode=model.cfg.state_output_mode,
        input_mode=model.cfg.post_deq_input,
        return_state=True,
    )
    return post_deq.state_out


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
) -> Tuple[float, float, dict]:
    was_training = model.training
    model.eval()

    total = 0.0
    metric_totals = {
        "top1": torch.tensor(0.0, device=device),
        "top5": torch.tensor(0.0, device=device),
        "top10": torch.tensor(0.0, device=device),
        "target_prob": torch.tensor(0.0, device=device),
        "target_rank": torch.tensor(0.0, device=device),
    }
    metric_count = 0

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
        metrics = next_token_prediction_metrics(logits, y)
        for name, value in metrics.items():
            metric_totals[name] += value
        metric_count += 1

    if was_training:
        model.train()

    avg = total / max(1, steps)
    ppl = float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))
    audit = {}
    add_prediction_metrics(audit, "eval_random", metric_totals, metric_count)
    return avg, ppl, audit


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
    total_post_comm_only = 0.0
    total_zero_state_readout = 0.0
    total_prev_state_only = 0.0
    readout_audit_count = 0
    ce_pos_sum = torch.zeros(seq_len, device=device)
    ce_without_readout_pos_sum = torch.zeros(seq_len, device=device)
    ce_pos_count = 0
    prediction_metric_names = ("top1", "top5", "top10", "target_prob", "target_rank")
    pred_totals = {
        "eval_stateful": {name: torch.tensor(0.0, device=device) for name in prediction_metric_names},
        "eval_stateful_without_readout": {
            name: torch.tensor(0.0, device=device) for name in prediction_metric_names
        },
        "eval_stateful_post_comm_only": {
            name: torch.tensor(0.0, device=device) for name in prediction_metric_names
        },
        "eval_stateful_zero_state_readout": {
            name: torch.tensor(0.0, device=device) for name in prediction_metric_names
        },
        "eval_stateful_prev_state_only": {
            name: torch.tensor(0.0, device=device) for name in prediction_metric_names
        },
    }
    pred_count = 0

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
        metrics = next_token_prediction_metrics(logits, y)
        for name, value in metrics.items():
            pred_totals["eval_stateful"][name] += value
        if sequence_stateful and model.external_state_backend is not None:
            logits_without_readout = model.lm_head(model.final_norm(z_star))
            loss_without_readout = F.cross_entropy(
                logits_without_readout.view(-1, model.cfg.vocab_size),
                y.reshape(-1),
            )
            z_post_comm_only = post_deq_readout_and_state_write(
                communication=model.deq_core.communication,
                post_deq_adapter=model.post_deq_adapter,
                backend=None,
                z_star=z_star,
                state_in=None,
                output_mode=model.cfg.state_output_mode,
                input_mode=model.cfg.post_deq_input,
                return_state=False,
            ).z_readout_input
            logits_post_comm_only = model.lm_head(model.final_norm(z_post_comm_only))
            loss_post_comm_only = F.cross_entropy(
                logits_post_comm_only.view(-1, model.cfg.vocab_size),
                y.reshape(-1),
            )
            zero_state = (
                zero_like_sequence_state(rwkv_state)
                if rwkv_state is not None
                else None
            )
            zero_state_readout = post_deq_readout_and_state_write(
                communication=model.deq_core.communication,
                post_deq_adapter=model.post_deq_adapter,
                backend=model.external_state_backend,
                z_star=z_star,
                state_in=zero_state,
                output_mode=model.cfg.state_output_mode,
                input_mode=model.cfg.post_deq_input,
                return_state=False,
            )
            logits_zero_state_readout = model.lm_head(
                model.final_norm(zero_state_readout.z_for_logits)
            )
            loss_zero_state_readout = F.cross_entropy(
                logits_zero_state_readout.view(-1, model.cfg.vocab_size),
                y.reshape(-1),
            )
            logits_prev_state_only = None
            if hasattr(model.external_state_backend, "read_prev_state_only"):
                z_prev_state_only = model.external_state_backend.read_prev_state_only(
                    zero_state_readout.z_readout_input,
                    rwkv_state,
                )
                logits_prev_state_only = model.lm_head(
                    model.final_norm(z_prev_state_only)
                )
                loss_prev_state_only = F.cross_entropy(
                    logits_prev_state_only.view(-1, model.cfg.vocab_size),
                    y.reshape(-1),
                )
                total_prev_state_only += float(loss_prev_state_only.cpu())
            total_without_readout += float(loss_without_readout.cpu())
            total_post_comm_only += float(loss_post_comm_only.cpu())
            total_zero_state_readout += float(loss_zero_state_readout.cpu())
            metric_sources = [
                ("eval_stateful_without_readout", logits_without_readout),
                ("eval_stateful_post_comm_only", logits_post_comm_only),
                ("eval_stateful_zero_state_readout", logits_zero_state_readout),
            ]
            if logits_prev_state_only is not None:
                metric_sources.append(
                    ("eval_stateful_prev_state_only", logits_prev_state_only)
                )
            for metric_prefix, metric_logits in metric_sources:
                metrics = next_token_prediction_metrics(metric_logits, y)
                for name, value in metrics.items():
                    pred_totals[metric_prefix][name] += value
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
        pred_count += 1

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
    add_prediction_metrics(audit, "eval_stateful", pred_totals["eval_stateful"], pred_count)
    if readout_audit_count > 0:
        for metric_prefix in (
            "eval_stateful_without_readout",
            "eval_stateful_post_comm_only",
            "eval_stateful_zero_state_readout",
            "eval_stateful_prev_state_only",
        ):
            add_prediction_metrics(
                audit,
                metric_prefix,
                pred_totals[metric_prefix],
                readout_audit_count,
            )
        avg_without_readout = total_without_readout / readout_audit_count
        avg_post_comm_only = total_post_comm_only / readout_audit_count
        avg_zero_state_readout = total_zero_state_readout / readout_audit_count
        avg_prev_state_only = (
            total_prev_state_only / readout_audit_count
            if total_prev_state_only > 0.0
            else float("nan")
        )
        readout_loss_gain = avg_without_readout - avg
        post_comm_gain = avg_without_readout - avg_post_comm_only
        zero_state_backend_gain = avg_post_comm_only - avg_zero_state_readout
        backend_transform_gain = avg_without_readout - avg_zero_state_readout
        recurrent_state_gain = avg_zero_state_readout - avg
        prev_state_gain = avg_without_readout - avg_prev_state_only
        current_block_gain = avg_without_readout - avg_zero_state_readout
        audit["eval_stateful_without_readout_loss"] = avg_without_readout
        audit["eval_stateful_z_star_only_loss"] = avg_without_readout
        audit["eval_stateful_without_readout_ppl"] = float(
            torch.exp(torch.tensor(avg_without_readout)).clamp(max=1.0e6)
        )
        audit["eval_stateful_z_star_only_ppl"] = audit[
            "eval_stateful_without_readout_ppl"
        ]
        audit["eval_stateful_post_comm_only_loss"] = avg_post_comm_only
        audit["eval_stateful_post_deq_input_only_loss"] = avg_post_comm_only
        audit["eval_stateful_post_comm_only_ppl"] = float(
            torch.exp(torch.tensor(avg_post_comm_only)).clamp(max=1.0e6)
        )
        audit["eval_stateful_post_deq_input_only_ppl"] = audit[
            "eval_stateful_post_comm_only_ppl"
        ]
        audit["eval_stateful_zero_state_readout_loss"] = avg_zero_state_readout
        audit["eval_stateful_zero_state_readout_ppl"] = float(
            torch.exp(torch.tensor(avg_zero_state_readout)).clamp(max=1.0e6)
        )
        audit["eval_stateful_prev_state_only_loss"] = avg_prev_state_only
        audit["eval_stateful_prev_state_only_ppl"] = float(
            torch.exp(torch.tensor(avg_prev_state_only)).clamp(max=1.0e6)
        ) if math.isfinite(avg_prev_state_only) else float("nan")
        audit["eval_stateful_readout_loss_gain"] = readout_loss_gain
        audit["eval_stateful_post_comm_gain"] = post_comm_gain
        audit["eval_stateful_zero_state_backend_gain"] = zero_state_backend_gain
        audit["eval_stateful_backend_transform_gain"] = backend_transform_gain
        audit["eval_stateful_recurrent_state_gain"] = recurrent_state_gain
        audit["eval_stateful_prev_state_gain"] = prev_state_gain
        audit["eval_stateful_current_block_gain"] = current_block_gain
        audit["eval_stateful_recurrent_gain_frac_of_readout_gain"] = safe_ratio(
            recurrent_state_gain,
            readout_loss_gain,
        )
        audit["eval_stateful_readout_gain_frac_of_without"] = safe_ratio(
            readout_loss_gain,
            avg_without_readout,
        )
        audit["eval_stateful_readout_gain_frac_of_loss"] = safe_ratio(
            readout_loss_gain,
            avg,
        )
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
            audit["eval_stateful_readout_gain_pos_spread"] = float(
                (gain_by_pos.max() - gain_by_pos.min()).cpu()
            )
            audit["eval_stateful_readout_gain_pos_last_minus_first"] = float(
                (gain_by_pos[last].mean() - gain_by_pos[first].mean()).cpu()
            )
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
    parser.add_argument(
        "--deq-core-predictive-conv",
        action="store_true",
        help=(
            "Experimental intra-DEQ causal depthwise conv on the combined "
            "z/x/state hidden h before the candidate MLP. Default off."
        ),
    )
    parser.add_argument("--deq-core-predictive-kernel-size", type=int, default=3)
    parser.add_argument("--deq-core-predictive-scale-init", type=float, default=-2.0)
    parser.add_argument(
        "--deq-core-kv-readout",
        action="store_true",
        help=(
            "Experimental read-only causal KV readout inside f_theta. It does "
            "not own or update persistent state; default off."
        ),
    )
    parser.add_argument("--deq-core-kv-readout-scale-init", type=float, default=-1.5)
    parser.add_argument(
        "--deq-core-step-gate",
        action="store_true",
        help=(
            "Experimental adaptive DEQ update gate: z_next = z + beta * "
            "sigmoid(Wg(h)) * (candidate - z). Default off."
        ),
    )
    parser.add_argument("--deq-core-step-gate-bias", type=float, default=2.0)
    parser.add_argument(
        "--deq-core-scaled-delta",
        action="store_true",
        help=(
            "Experimental f_theta stabilization: candidate = norm(h + "
            "sigmoid(scale) * MLP(norm(h))). Default off preserves the "
            "existing candidate equation."
        ),
    )
    parser.add_argument("--deq-core-delta-scale-init", type=float, default=-1.5)
    parser.add_argument(
        "--deq-residual-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Experimental equilibrium regularizer. Adds weight * "
            "mean((f_theta(z_star) - z_star.detach())^2). Default 0."
        ),
    )
    parser.add_argument(
        "--deq-core-candidate-gate",
        action="store_true",
        help=(
            "Experimental intra-DEQ candidate gate: candidate = norm(h + "
            "sigmoid(Wg(h)) * MLP(h)). Default off."
        ),
    )
    parser.add_argument("--deq-core-candidate-gate-bias", type=float, default=2.0)
    parser.add_argument(
        "--deq-core-predictive-branch",
        action="store_true",
        help=(
            "Experimental low-rank predictive residual branch inside f_theta's "
            "candidate path. Default off; use explicit flags for z_star "
            "predictivity ablations."
        ),
    )
    parser.add_argument("--deq-core-predictive-branch-rank", type=int, default=32)
    parser.add_argument(
        "--deq-core-predictive-branch-scale-init",
        type=float,
        default=-2.0,
    )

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
            "Use the current validated AIDEEN default path: --comm predictive_kv_mix "
            "--stateless-kv-output-scale-init -1.5 "
            "--state-backend selective_kv --state-context-mode film "
            "--state-output-mode read_and_write --post-deq-input adapter "
            "--post-deq-adapter predictive_kv --deq-core-predictive-conv "
            "--deq-core-predictive-scale-init -1.5 --deq-core-kv-readout "
            "--deq-core-kv-readout-scale-init -0.25 --selective-kv-decay-mode logit_mod "
            "--selective-kv-decay-min 0.10 --selective-kv-decay-max 0.95 "
            "--z-star-aux-weight 0.025."
        ),
    )
    parser.add_argument(
        "--aideen-v2",
        action="store_true",
        help=(
            "Alias for the current validated AIDEEN default. Kept so existing "
            "v2 comparison commands remain reproducible."
        ),
    )
    parser.add_argument(
        "--aideen-fast",
        action="store_true",
        help=(
            "Use the faster AIDEEN baseline path: --comm rwkv_token_mix with "
            "the same selective_kv backend, state FiLM, decay range, and "
            "z-star aux settings as --aideen."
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
            "stateless_kv_read",
            "predictive_kv_mix",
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
    parser.add_argument(
        "--z-star-aux-final-weight",
        type=float,
        default=-1.0,
        help=(
            "Optional final z-star aux weight for a linear schedule. Negative "
            "keeps --z-star-aux-weight constant. This is experimental and does "
            "not affect defaults."
        ),
    )
    parser.add_argument(
        "--z-star-aux-anneal-steps",
        type=int,
        default=0,
        help=(
            "Number of steps for the optional linear z-star aux schedule from "
            "--z-star-aux-weight to --z-star-aux-final-weight. Default 0 keeps "
            "the weight constant."
        ),
    )
    parser.add_argument(
        "--comm-aux-weight",
        type=float,
        default=0.0,
        help=(
            "Experimental auxiliary CE loss from "
            "lm_head(final_norm(communication(z_star))). This pressures the "
            "intra-DEQ communication output to be predictive before the "
            "post-DEQ backend. Default 0 preserves baseline training."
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
        "--post-deq-input",
        choices=("comm", "z_star", "adapter"),
        default="comm",
        help=(
            "Input used by the post-DEQ backend/readout and state writer. "
            "comm preserves the calibrated path communication(z*) -> backend; "
            "z_star tests direct backend(z*) without an extra post-DEQ comm pass; "
            "adapter uses a dedicated backend-facing post-DEQ adapter."
        ),
    )
    parser.add_argument(
        "--post-deq-adapter",
        choices=("identity", "backend_kv", "predictive_kv"),
        default="identity",
        help=(
            "Dedicated post-DEQ adapter used only when --post-deq-input adapter. "
            "identity is a no-op; backend_kv is a lightweight gated adapter; "
            "predictive_kv is a causal KV/local preconditioner for preparing "
            "z* for the persistent KV backend."
        ),
    )
    parser.add_argument(
        "--post-deq-adapter-scale-init",
        type=float,
        default=-2.0,
        help="Initial logit for the backend_kv post-DEQ adapter residual scale.",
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
        "--stateless-kv-output-scale-init",
        type=float,
        default=-2.0,
        help=(
            "Initial logit for the stateless_kv_read residual scale. This is "
            "separate from selective_kv_output_scale_init so comm and backend "
            "can be calibrated independently."
        ),
    )
    parser.add_argument(
        "--state-context-read-norm",
        choices=("none", "rms"),
        default="none",
        help="Normalize only the persistent state read injected into the DEQ context.",
    )
    parser.add_argument(
        "--deq-jacobian-probe",
        action="store_true",
        help=(
            "Audit-only local Jacobian-vector probe at z*. Uses deterministic "
            "probe vectors and does not change training dynamics. Default off."
        ),
    )
    parser.add_argument("--deq-jacobian-probe-samples", type=int, default=1)
    parser.add_argument(
        "--deq-iteration-trace",
        action="store_true",
        help=(
            "Audit-only manual fixed-point residual trace from z0. Replays "
            "f_theta without optimizer/RNG changes. Default off."
        ),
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

    aideen_preset_count = sum(
        int(enabled)
        for enabled in (args.aideen, args.aideen_v2, args.aideen_fast)
    )
    if aideen_preset_count > 1:
        raise ValueError("Use only one preset: --aideen, --aideen-v2, or --aideen-fast")

    if aideen_preset_count:
        if args.aideen_fast:
            preset_name = "--aideen-fast"
            preset_comm = "rwkv_token_mix"
            preset_stateless_scale = -2.0
            preset_post_deq_input = "comm"
            preset_post_deq_adapter = "identity"
            preset_predictive_conv = False
            preset_predictive_kernel_size = 3
            preset_predictive_scale_init = -2.0
            preset_core_kv_readout = False
            preset_core_kv_readout_scale_init = -1.5
        elif args.aideen_v2:
            preset_name = "--aideen-v2"
            preset_comm = "predictive_kv_mix"
            preset_stateless_scale = -1.5
            preset_post_deq_input = "adapter"
            preset_post_deq_adapter = "predictive_kv"
            preset_predictive_conv = True
            preset_predictive_kernel_size = 3
            preset_predictive_scale_init = -1.5
            preset_core_kv_readout = True
            preset_core_kv_readout_scale_init = -0.25
        else:
            preset_name = "--aideen"
            preset_comm = "predictive_kv_mix"
            preset_stateless_scale = -1.5
            preset_post_deq_input = "adapter"
            preset_post_deq_adapter = "predictive_kv"
            preset_predictive_conv = True
            preset_predictive_kernel_size = 3
            preset_predictive_scale_init = -1.5
            preset_core_kv_readout = True
            preset_core_kv_readout_scale_init = -0.25
        if was_passed("--comm") and args.comm != preset_comm:
            raise ValueError(f"{preset_name} conflicts with explicit --comm; use --comm {preset_comm}")
        if was_passed("--state-backend") and args.state_backend != "selective_kv":
            raise ValueError(
                f"{preset_name} conflicts with explicit --state-backend; "
                "use --state-backend selective_kv"
            )
        if was_passed("--state-context-mode") and args.state_context_mode != "film":
            raise ValueError(f"{preset_name} conflicts with explicit --state-context-mode; use --state-context-mode film")
        if was_passed("--state-output-mode") and args.state_output_mode != "read_and_write":
            raise ValueError(
                f"{preset_name} conflicts with explicit --state-output-mode; "
                "use --state-output-mode read_and_write"
            )
        if was_passed("--post-deq-input") and args.post_deq_input != preset_post_deq_input:
            raise ValueError(
                f"{preset_name} conflicts with explicit --post-deq-input; "
                f"use --post-deq-input {preset_post_deq_input}"
            )
        if was_passed("--post-deq-adapter") and args.post_deq_adapter != preset_post_deq_adapter:
            raise ValueError(
                f"{preset_name} conflicts with explicit --post-deq-adapter; "
                f"use --post-deq-adapter {preset_post_deq_adapter}"
            )
        if was_passed("--selective-kv-decay-mode") and args.selective_kv_decay_mode != "logit_mod":
            raise ValueError(
                f"{preset_name} conflicts with explicit selective-kv decay mode; "
                "use --selective-kv-decay-mode logit_mod"
            )
        if was_passed("--z-star-aux-weight") and args.z_star_aux_weight != 0.025:
            raise ValueError(
                f"{preset_name} conflicts with explicit z-star aux weight; "
                "use --z-star-aux-weight 0.025"
            )
        if was_passed("--z-star-aux-final-weight") or was_passed("--z-star-aux-anneal-steps"):
            raise ValueError(
                f"{preset_name} conflicts with z-star aux scheduling; "
                "use explicit flags instead of the preset for z-star aux ablations"
            )
        if (
            was_passed("--deq-core-predictive-conv")
            and args.deq_core_predictive_conv != preset_predictive_conv
        ):
            raise ValueError(
                f"{preset_name} conflicts with explicit --deq-core-predictive-conv"
            )
        if (
            was_passed("--deq-core-predictive-kernel-size")
            and args.deq_core_predictive_kernel_size != preset_predictive_kernel_size
        ):
            raise ValueError(
                f"{preset_name} conflicts with explicit predictive kernel size; "
                f"use --deq-core-predictive-kernel-size {preset_predictive_kernel_size}"
            )
        if (
            was_passed("--deq-core-predictive-scale-init")
            and args.deq_core_predictive_scale_init != preset_predictive_scale_init
        ):
            raise ValueError(
                f"{preset_name} conflicts with explicit predictive scale; "
                f"use --deq-core-predictive-scale-init {preset_predictive_scale_init}"
            )
        if (
            was_passed("--deq-core-kv-readout")
            and args.deq_core_kv_readout != preset_core_kv_readout
        ):
            raise ValueError(
                f"{preset_name} conflicts with explicit --deq-core-kv-readout"
            )
        if (
            was_passed("--deq-core-kv-readout-scale-init")
            and args.deq_core_kv_readout_scale_init != preset_core_kv_readout_scale_init
        ):
            raise ValueError(
                f"{preset_name} conflicts with explicit core KV readout scale; "
                f"use --deq-core-kv-readout-scale-init {preset_core_kv_readout_scale_init}"
            )
        if was_passed("--deq-core-step-gate") or was_passed("--deq-core-step-gate-bias"):
            raise ValueError(
                f"{preset_name} conflicts with core step gate; "
                "use explicit flags instead of the preset for DEQ dynamics ablations"
            )
        if was_passed("--deq-core-scaled-delta") or was_passed("--deq-core-delta-scale-init"):
            raise ValueError(
                f"{preset_name} conflicts with scaled candidate delta; "
                "use explicit flags instead of the preset for f_theta ablations"
            )
        if (
            was_passed("--deq-core-predictive-branch")
            or was_passed("--deq-core-predictive-branch-rank")
            or was_passed("--deq-core-predictive-branch-scale-init")
        ):
            raise ValueError(
                f"{preset_name} conflicts with predictive branch ablations; "
                "use explicit flags instead of the preset for f_theta ablations"
            )
        if was_passed("--deq-residual-loss-weight") and args.deq_residual_loss_weight != 0.0:
            raise ValueError(
                f"{preset_name} conflicts with DEQ residual loss; "
                "use explicit flags instead of the preset for residual regularization ablations"
            )
        if was_passed("--comm-aux-weight") and args.comm_aux_weight != 0.0:
            raise ValueError(
                f"{preset_name} conflicts with explicit comm aux weight; "
                "use explicit flags instead of the preset for comm aux ablations"
            )
        if was_passed("--selective-kv-decay-min") and args.selective_kv_decay_min != 0.10:
            raise ValueError(
                f"{preset_name} conflicts with explicit selective-kv decay min; "
                "use --selective-kv-decay-min 0.10"
            )
        if was_passed("--selective-kv-decay-max") and args.selective_kv_decay_max != 0.95:
            raise ValueError(
                f"{preset_name} conflicts with explicit selective-kv decay max; "
                "use --selective-kv-decay-max 0.95"
            )
        args.comm = preset_comm
        args.state_backend = "selective_kv"
        args.state_context_mode = "film"
        args.state_output_mode = "read_and_write"
        args.post_deq_input = preset_post_deq_input
        args.post_deq_adapter = preset_post_deq_adapter
        args.deq_core_predictive_conv = preset_predictive_conv
        args.deq_core_predictive_kernel_size = preset_predictive_kernel_size
        args.deq_core_predictive_scale_init = preset_predictive_scale_init
        args.deq_core_kv_readout = preset_core_kv_readout
        args.deq_core_kv_readout_scale_init = preset_core_kv_readout_scale_init
        args.selective_kv_decay_mode = "logit_mod"
        args.selective_kv_decay_min = 0.10
        args.selective_kv_decay_max = 0.95
        args.z_star_aux_weight = 0.025
        if not was_passed("--stateless-kv-output-scale-init"):
            args.stateless_kv_output_scale_init = preset_stateless_scale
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
        deq_core_predictive_conv=args.deq_core_predictive_conv,
        deq_core_predictive_kernel_size=args.deq_core_predictive_kernel_size,
        deq_core_predictive_scale_init=args.deq_core_predictive_scale_init,
        deq_core_kv_readout=args.deq_core_kv_readout,
        deq_core_kv_readout_scale_init=args.deq_core_kv_readout_scale_init,
        deq_core_step_gate=args.deq_core_step_gate,
        deq_core_step_gate_bias=args.deq_core_step_gate_bias,
        deq_core_scaled_delta=args.deq_core_scaled_delta,
        deq_core_delta_scale_init=args.deq_core_delta_scale_init,
        deq_core_candidate_gate=args.deq_core_candidate_gate,
        deq_core_candidate_gate_bias=args.deq_core_candidate_gate_bias,
        deq_core_predictive_branch=args.deq_core_predictive_branch,
        deq_core_predictive_branch_rank=args.deq_core_predictive_branch_rank,
        deq_core_predictive_branch_scale_init=args.deq_core_predictive_branch_scale_init,
        mlp_mult=args.mlp_mult,
        comm=args.comm,
        state_backend=args.state_backend,
        state_context_mode=args.state_context_mode,
        state_output_mode=args.state_output_mode,
        post_deq_input=args.post_deq_input,
        post_deq_adapter=args.post_deq_adapter,
        post_deq_adapter_scale_init=args.post_deq_adapter_scale_init,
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
        stateless_kv_output_scale_init=args.stateless_kv_output_scale_init,
        state_context_read_norm=args.state_context_read_norm,
        deq_jacobian_probe=args.deq_jacobian_probe,
        deq_jacobian_probe_samples=args.deq_jacobian_probe_samples,
        deq_iteration_trace=args.deq_iteration_trace,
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
        f"deq_core_predictive_conv={int(args.deq_core_predictive_conv)} "
        f"deq_core_predictive_kernel_size={args.deq_core_predictive_kernel_size} "
        f"deq_core_predictive_scale_init={args.deq_core_predictive_scale_init} "
        f"deq_core_kv_readout={int(args.deq_core_kv_readout)} "
        f"deq_core_kv_readout_scale_init={args.deq_core_kv_readout_scale_init} "
        f"deq_core_step_gate={int(args.deq_core_step_gate)} "
        f"deq_core_step_gate_bias={args.deq_core_step_gate_bias} "
        f"deq_core_scaled_delta={int(args.deq_core_scaled_delta)} "
        f"deq_core_delta_scale_init={args.deq_core_delta_scale_init} "
        f"deq_residual_loss_weight={args.deq_residual_loss_weight} "
        f"deq_core_candidate_gate={int(args.deq_core_candidate_gate)} "
        f"deq_core_candidate_gate_bias={args.deq_core_candidate_gate_bias} "
        f"deq_core_predictive_branch={int(args.deq_core_predictive_branch)} "
        f"deq_core_predictive_branch_rank={args.deq_core_predictive_branch_rank} "
        f"deq_core_predictive_branch_scale_init={args.deq_core_predictive_branch_scale_init} "
        f"torchdeq={int(get_deq is not None)} "
        f"comm={args.comm} n_heads={args.n_heads} "
        f"state_backend={args.state_backend} "
        f"state_context_mode={args.state_context_mode} "
        f"state_output_mode={args.state_output_mode} "
        f"post_deq_input={args.post_deq_input} "
        f"post_deq_adapter={args.post_deq_adapter} "
        f"post_deq_adapter_scale_init={args.post_deq_adapter_scale_init} "
        f"scan_impl={args.scan_impl} scan_chunk_size={args.scan_chunk_size} "
        f"stateful={int(stateful)} "
        f"state_scale={args.state_scale} "
        f"aideen={int(args.aideen)} "
        f"aideen_v2={int(args.aideen_v2)} "
        f"aideen_fast={int(args.aideen_fast)} "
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
        f"stateless_kv_output_scale_init={args.stateless_kv_output_scale_init} "
        f"state_context_read_norm={args.state_context_read_norm} "
        f"deq_jacobian_probe={int(args.deq_jacobian_probe)} "
        f"deq_jacobian_probe_samples={args.deq_jacobian_probe_samples} "
        f"deq_iteration_trace={int(args.deq_iteration_trace)} "
        f"z_star_aux_weight={args.z_star_aux_weight} "
        f"z_star_aux_final_weight={args.z_star_aux_final_weight} "
        f"z_star_aux_anneal_steps={args.z_star_aux_anneal_steps} "
        f"comm_aux_weight={args.comm_aux_weight} "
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

    running = torch.zeros((), device=device)
    running_count = 0
    last_log_time = time.perf_counter()

    deq_state = None
    rwkv_state = None
    best_val = None

    for step in range(1, args.steps + 1):
        collect_train_stats = step % args.log_every == 0 or step == 1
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

            reset_rate = (
                float(reset_mask.float().mean().cpu()) if collect_train_stats else 0.0
            )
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
            collect_stats=collect_train_stats,
        )
        assert_finite_tensor("train.logits", logits, args.debug_finite_checks)
        assert_finite_tensor("train.z_star", z_star, args.debug_finite_checks)

        main_loss = F.cross_entropy(
            logits.view(-1, cfg.vocab_size),
            y.reshape(-1),
        )
        loss = main_loss
        z_star_aux_weight = args.z_star_aux_weight
        if args.z_star_aux_final_weight >= 0.0 and args.z_star_aux_anneal_steps > 0:
            progress = min(1.0, max(0.0, step / float(args.z_star_aux_anneal_steps)))
            z_star_aux_weight = (
                args.z_star_aux_weight
                + progress * (args.z_star_aux_final_weight - args.z_star_aux_weight)
            )

        z_star_aux_loss = None
        if z_star_aux_weight > 0.0:
            z_star_logits = model.lm_head(model.final_norm(z_star))
            z_star_aux_loss = F.cross_entropy(
                z_star_logits.view(-1, cfg.vocab_size),
                y.reshape(-1),
            )
            loss = main_loss + z_star_aux_weight * z_star_aux_loss
        comm_aux_loss = None
        if args.comm_aux_weight > 0.0:
            comm_z_star = communication_forward_block(
                model.deq_core.communication,
                z_star,
                state_in=None,
                return_state=False,
            )
            comm_aux_logits = model.lm_head(model.final_norm(comm_z_star))
            comm_aux_loss = F.cross_entropy(
                comm_aux_logits.view(-1, cfg.vocab_size),
                y.reshape(-1),
            )
            loss = loss + args.comm_aux_weight * comm_aux_loss
        deq_residual_loss = None
        if args.deq_residual_loss_weight > 0.0:
            x_b_residual = model.embed(x)
            _, residual_state_context = build_state_context(
                rwkv_state if stateful else None,
                scale=args.state_scale,
                backend_name=args.state_backend,
                read_norm=args.state_context_read_norm,
                batch=x.shape[0],
                seq_len=x.shape[1],
                d_model=cfg.d_model,
                device=x_b_residual.device,
                dtype=x_b_residual.dtype,
            )
            f_z_star = model.deq_core(
                z_star,
                x_b_residual,
                state_context=residual_state_context,
            )
            deq_residual_loss = F.mse_loss(f_z_star, z_star.detach())
            loss = loss + args.deq_residual_loss_weight * deq_residual_loss
        assert_finite_tensor("train.loss", loss, args.debug_finite_checks)
        if z_star_aux_loss is not None:
            assert_finite_tensor("train.z_star_aux_loss", z_star_aux_loss, args.debug_finite_checks)
            if collect_train_stats:
                stats["z_star_aux_loss"] = float(z_star_aux_loss.detach().cpu())
        else:
            if collect_train_stats:
                stats["z_star_aux_loss"] = 0.0
        if comm_aux_loss is not None:
            assert_finite_tensor("train.comm_aux_loss", comm_aux_loss, args.debug_finite_checks)
            if collect_train_stats:
                stats["comm_aux_loss"] = float(comm_aux_loss.detach().cpu())
        else:
            if collect_train_stats:
                stats["comm_aux_loss"] = 0.0
        if deq_residual_loss is not None:
            assert_finite_tensor(
                "train.deq_residual_loss",
                deq_residual_loss,
                args.debug_finite_checks,
            )
            if collect_train_stats:
                stats["deq_residual_loss"] = float(deq_residual_loss.detach().cpu())
        else:
            if collect_train_stats:
                stats["deq_residual_loss"] = 0.0
        if collect_train_stats:
            stats["main_loss"] = float(main_loss.detach().cpu())
            stats["z_star_aux_weight"] = float(z_star_aux_weight)
            stats["comm_aux_weight"] = float(args.comm_aux_weight)
            stats["deq_residual_loss_weight"] = float(args.deq_residual_loss_weight)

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
            if collect_train_stats:
                stats["state_value_rms"] = rms_float(rwkv_state.kv_state)
                stats["state_den_rms"] = rms_float(rwkv_state.k_state)
                stats["state_prev_zn_rms"] = rms_float(rwkv_state.prev_zn)
                stats["state_ratio_rms"] = rms_float(
                    rwkv_state.kv_state / rwkv_state.k_state.abs().clamp_min(1.0e-6)
                )
                stats["state_enabled"] = 1.0
        else:
            rwkv_state = None

        running = running + loss.detach()
        running_count += 1

        if step % args.log_every == 0 or step == 1:
            now = time.perf_counter()
            elapsed = max(1.0e-9, now - last_log_time)
            last_log_time = now

            tokens_processed = running_count * args.batch_size * args.seq_len
            tok_per_sec = tokens_processed / elapsed

            avg = float((running / max(1, running_count)).cpu())
            running = torch.zeros((), device=device)
            running_count = 0

            ppl = torch.exp(loss.detach()).clamp(max=1.0e6).item()
            aideen_log = ""
            if "rwkv_token_mix_value_rms" in stats:
                aideen_log += (
                    f" rwkv_token_mix_value_rms={stats['rwkv_token_mix_value_rms']:.6f}"
                    f" rwkv_token_mix_delta_rms={stats['rwkv_token_mix_delta_rms']:.6f}"
                    f" rwkv_token_mix_output_scale={stats['rwkv_token_mix_output_scale']:.6f}"
                )
            for key in sorted(
                k for k in stats.keys()
                if k.startswith("comm_") and k not in ("comm_aux_loss", "comm_aux_weight")
            ):
                aideen_log += f" {key}={stats[key]:.6f}"
            for key in sorted(k for k in stats.keys() if k.startswith("post_deq_adapter_")):
                aideen_log += f" {key}={stats[key]:.6f}"
            for key in sorted(
                k for k in stats.keys()
                if k.startswith("deq_trace_") or k.startswith("deq_jvp_")
            ):
                aideen_log += f" {key}={stats[key]:.6f}"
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
                f"comm_aux_loss={stats['comm_aux_loss']:.4f} "
                f"comm_aux_weight={stats['comm_aux_weight']:.4f} "
                f"deq_residual_loss={stats['deq_residual_loss']:.6f} "
                f"deq_residual_loss_weight={stats['deq_residual_loss_weight']:.4f} "
                f"avg_window_loss={avg:.4f} "
                f"deq_abs={stats['deq_abs_lowest']:.6f} "
                f"deq_rel={stats['deq_rel_lowest']:.6f} "
                f"deq_nstep={stats['deq_nstep']:.1f} "
                f"deq_bypass={stats['deq_bypass_active']:.0f} "
                f"deq_residual={stats['deq_residual_rms']:.6f} "
                f"deq_residual_to_z_star={stats['deq_residual_to_z_star']:.6f} "
                f"deq_residual_to_candidate_delta={stats['deq_residual_to_candidate_delta']:.6f} "
                f"deq_residual_candidate_delta_cosine={stats['deq_residual_candidate_delta_cosine']:.6f} "
                f"z0_rms={stats['z0_rms']:.6f} "
                f"z_star_rms={stats['z_star_rms']:.6f} "
                f"x_rms={stats['x_rms']:.6f} "
                f"z_star_x_cosine={stats['z_star_x_cosine']:.6f} "
                f"z_star_comm_cosine={stats['z_star_comm_cosine']:.6f} "
                f"z_star_candidate_cosine={stats['z_star_candidate_cosine']:.6f} "
                f"candidate_x_cosine={stats['candidate_x_cosine']:.6f} "
                f"path_embed_rms={stats['path_embed_rms']:.6f} "
                f"path_state_raw_context_rms={stats['path_state_raw_context_rms']:.6f} "
                f"path_state_scaled_context_rms={stats['path_state_scaled_context_rms']:.6f} "
                f"path_deq_comm_rms={stats['path_deq_comm_rms']:.6f} "
                f"path_deq_comm_delta_rms={stats['path_deq_comm_delta_rms']:.6f} "
                f"path_deq_comm_delta_to_z_star={stats['path_deq_comm_delta_to_z_star']:.6f} "
                f"path_deq_z_part_rms={stats['path_deq_z_part_rms']:.6f} "
                f"path_deq_x_part_rms={stats['path_deq_x_part_rms']:.6f} "
                f"path_state_injection_rms={stats['path_state_injection_rms']:.6f} "
                f"path_state_injection_to_h={stats['path_state_injection_to_h']:.6f} "
                f"path_state_context_to_z_star={stats['path_state_context_to_z_star']:.6f} "
                f"path_deq_h_rms={stats['path_deq_h_rms']:.6f} "
                f"path_deq_h_pre_core_kv_readout_rms={stats['path_deq_h_pre_core_kv_readout_rms']:.6f} "
                f"path_deq_core_kv_readout_active={stats['path_deq_core_kv_readout_active']:.0f} "
                f"path_deq_core_kv_readout_delta_rms={stats['path_deq_core_kv_readout_delta_rms']:.6f} "
                f"path_deq_core_kv_readout_delta_to_h={stats['path_deq_core_kv_readout_delta_to_h']:.6f} "
                f"path_deq_core_kv_readout_scale={stats['path_deq_core_kv_readout_scale']:.6f} "
                f"path_deq_h_pre_predictive_rms={stats['path_deq_h_pre_predictive_rms']:.6f} "
                f"path_deq_predictive_conv_active={stats['path_deq_predictive_conv_active']:.0f} "
                f"path_deq_predictive_conv_delta_rms={stats['path_deq_predictive_conv_delta_rms']:.6f} "
                f"path_deq_predictive_conv_delta_to_h={stats['path_deq_predictive_conv_delta_to_h']:.6f} "
                f"path_deq_predictive_conv_scale={stats['path_deq_predictive_conv_scale']:.6f} "
                f"path_deq_candidate_gate_active={stats['path_deq_candidate_gate_active']:.0f} "
                f"path_deq_candidate_gate_mean={stats['path_deq_candidate_gate_mean']:.6f} "
                f"path_deq_candidate_gate_std={stats['path_deq_candidate_gate_std']:.6f} "
                f"path_deq_scaled_delta_active={stats['path_deq_scaled_delta_active']:.0f} "
                f"path_deq_delta_scale={stats['path_deq_delta_scale']:.6f} "
                f"path_deq_predictive_branch_active={stats['path_deq_predictive_branch_active']:.0f} "
                f"path_deq_predictive_branch_delta_rms={stats['path_deq_predictive_branch_delta_rms']:.6f} "
                f"path_deq_predictive_branch_delta_to_h={stats['path_deq_predictive_branch_delta_to_h']:.6f} "
                f"path_deq_predictive_branch_scale={stats['path_deq_predictive_branch_scale']:.6f} "
                f"path_deq_step_gate_active={stats['path_deq_step_gate_active']:.0f} "
                f"path_deq_step_gate_mean={stats['path_deq_step_gate_mean']:.6f} "
                f"path_deq_step_gate_std={stats['path_deq_step_gate_std']:.6f} "
                f"path_deq_mlp_rms={stats['path_deq_mlp_rms']:.6f} "
                f"path_deq_gated_mlp_rms={stats['path_deq_gated_mlp_rms']:.6f} "
                f"path_deq_candidate_rms={stats['path_deq_candidate_rms']:.6f} "
                f"path_deq_candidate_delta_rms={stats['path_deq_candidate_delta_rms']:.6f} "
                f"path_deq_candidate_delta_to_z_star={stats['path_deq_candidate_delta_to_z_star']:.6f} "
                f"path_deq_f_z_delta_rms={stats['path_deq_f_z_delta_rms']:.6f} "
                f"path_post_comm_rms={stats['path_post_comm_rms']:.6f} "
                f"path_post_adapter_input_rms={stats['path_post_adapter_input_rms']:.6f} "
                f"path_post_adapter_delta_rms={stats['path_post_adapter_delta_rms']:.6f} "
                f"path_post_adapter_delta_to_z_star={stats['path_post_adapter_delta_to_z_star']:.6f} "
                f"path_post_backend_out_rms={stats['path_post_backend_out_rms']:.6f} "
                f"path_post_backend_delta_rms={stats['path_post_backend_delta_rms']:.6f} "
                f"path_post_backend_delta_to_z_star={stats['path_post_backend_delta_to_z_star']:.6f} "
                f"path_post_backend_delta_to_comm={stats['path_post_backend_delta_to_comm']:.6f} "
                f"path_post_deq_readout_input_rms={stats['path_post_deq_readout_input_rms']:.6f} "
                f"path_post_deq_readout_out_rms={stats['path_post_deq_readout_out_rms']:.6f} "
                f"path_post_deq_readout_delta_rms={stats['path_post_deq_readout_delta_rms']:.6f} "
                f"path_post_deq_readout_delta_to_z_star={stats['path_post_deq_readout_delta_to_z_star']:.6f} "
                f"path_post_deq_readout_delta_to_input={stats['path_post_deq_readout_delta_to_input']:.6f} "
                f"path_post_deq_readout_total_delta_to_z_star={stats['path_post_deq_readout_total_delta_to_z_star']:.6f} "
                f"path_logits_input_rms={stats['path_logits_input_rms']:.6f} "
                f"path_logits_backend_bypass_delta_rms={stats['path_logits_backend_bypass_delta_rms']:.6f} "
                f"path_logits_rms={stats['path_logits_rms']:.6f} "
                f"contract_state_context_adapter_rms={stats['contract_state_context_adapter_rms']:.6f} "
                f"contract_recurrent_readout_delta_rms={stats['contract_recurrent_readout_delta_rms']:.6f} "
                f"contract_post_deq_readout_delta_rms={stats['contract_post_deq_readout_delta_rms']:.6f} "
                f"contract_post_deq_readout_active={stats['contract_post_deq_readout_active']:.0f} "
                f"contract_readout_delta_to_z_star={stats['contract_readout_delta_to_z_star']:.6f} "
                f"contract_readout_delta_to_comm_delta={stats['contract_readout_delta_to_comm_delta']:.6f} "
                f"contract_state_writer_active={stats['contract_state_writer_active']:.0f} "
                f"contract_state_writer_backend_calls={stats['contract_state_writer_backend_calls']:.0f} "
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
            eval_loss, eval_ppl, eval_random_audit = evaluate_random_windows(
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
                f"eval_random_top1={eval_random_audit['eval_random_top1']:.6f} "
                f"eval_random_top5={eval_random_audit['eval_random_top5']:.6f} "
                f"eval_random_top10={eval_random_audit['eval_random_top10']:.6f} "
                f"eval_random_target_prob={eval_random_audit['eval_random_target_prob']:.6f} "
                f"eval_random_target_rank={eval_random_audit['eval_random_target_rank']:.2f}"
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
                        f"top1={eval_stateful_audit['eval_stateful_top1']:.6f} "
                        f"top5={eval_stateful_audit['eval_stateful_top5']:.6f} "
                        f"top10={eval_stateful_audit['eval_stateful_top10']:.6f} "
                        f"target_prob={eval_stateful_audit['eval_stateful_target_prob']:.6f} "
                        f"target_rank={eval_stateful_audit['eval_stateful_target_rank']:.2f} "
                        f"without_top1="
                        f"{eval_stateful_audit['eval_stateful_without_readout_top1']:.6f} "
                        f"without_top5="
                        f"{eval_stateful_audit['eval_stateful_without_readout_top5']:.6f} "
                        f"without_top10="
                        f"{eval_stateful_audit['eval_stateful_without_readout_top10']:.6f} "
                        f"without_target_prob="
                        f"{eval_stateful_audit['eval_stateful_without_readout_target_prob']:.6f} "
                        f"without_target_rank="
                        f"{eval_stateful_audit['eval_stateful_without_readout_target_rank']:.2f} "
                        f"post_comm_top1="
                        f"{eval_stateful_audit['eval_stateful_post_comm_only_top1']:.6f} "
                        f"post_comm_top5="
                        f"{eval_stateful_audit['eval_stateful_post_comm_only_top5']:.6f} "
                        f"post_comm_target_prob="
                        f"{eval_stateful_audit['eval_stateful_post_comm_only_target_prob']:.6f} "
                        f"zero_state_top1="
                        f"{eval_stateful_audit['eval_stateful_zero_state_readout_top1']:.6f} "
                        f"zero_state_top5="
                        f"{eval_stateful_audit['eval_stateful_zero_state_readout_top5']:.6f} "
                        f"zero_state_target_prob="
                        f"{eval_stateful_audit['eval_stateful_zero_state_readout_target_prob']:.6f} "
                        f"prev_state_top1="
                        f"{eval_stateful_audit['eval_stateful_prev_state_only_top1']:.6f} "
                        f"prev_state_top5="
                        f"{eval_stateful_audit['eval_stateful_prev_state_only_top5']:.6f} "
                        f"prev_state_target_prob="
                        f"{eval_stateful_audit['eval_stateful_prev_state_only_target_prob']:.6f} "
                        f"without_readout_loss="
                        f"{eval_stateful_audit['eval_stateful_without_readout_loss']:.4f} "
                        f"without_readout_ppl="
                        f"{eval_stateful_audit['eval_stateful_without_readout_ppl']:.2f} "
                        f"post_comm_only_loss="
                        f"{eval_stateful_audit['eval_stateful_post_comm_only_loss']:.4f} "
                        f"post_comm_only_ppl="
                        f"{eval_stateful_audit['eval_stateful_post_comm_only_ppl']:.2f} "
                        f"zero_state_readout_loss="
                        f"{eval_stateful_audit['eval_stateful_zero_state_readout_loss']:.4f} "
                        f"zero_state_readout_ppl="
                        f"{eval_stateful_audit['eval_stateful_zero_state_readout_ppl']:.2f} "
                        f"prev_state_only_loss="
                        f"{eval_stateful_audit['eval_stateful_prev_state_only_loss']:.4f} "
                        f"prev_state_only_ppl="
                        f"{eval_stateful_audit['eval_stateful_prev_state_only_ppl']:.2f} "
                        f"readout_loss_gain="
                        f"{eval_stateful_audit['eval_stateful_readout_loss_gain']:+.6f} "
                        f"post_comm_gain="
                        f"{eval_stateful_audit['eval_stateful_post_comm_gain']:+.6f} "
                        f"zero_state_backend_gain="
                        f"{eval_stateful_audit['eval_stateful_zero_state_backend_gain']:+.6f} "
                        f"backend_transform_gain="
                        f"{eval_stateful_audit['eval_stateful_backend_transform_gain']:+.6f} "
                        f"prev_state_gain="
                        f"{eval_stateful_audit['eval_stateful_prev_state_gain']:+.6f} "
                        f"current_block_gain="
                        f"{eval_stateful_audit['eval_stateful_current_block_gain']:+.6f} "
                        f"recurrent_state_gain="
                        f"{eval_stateful_audit['eval_stateful_recurrent_state_gain']:+.6f} "
                        f"recurrent_gain_frac="
                        f"{eval_stateful_audit['eval_stateful_recurrent_gain_frac_of_readout_gain']:.6f} "
                        f"readout_gain_frac_without="
                        f"{eval_stateful_audit['eval_stateful_readout_gain_frac_of_without']:.6f} "
                        f"readout_gain_frac_loss="
                        f"{eval_stateful_audit['eval_stateful_readout_gain_frac_of_loss']:.6f}"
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
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_max']:+.6f} "
                            f"readout_gain_pos_spread="
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_spread']:+.6f} "
                            f"readout_gain_pos_last_minus_first="
                            f"{eval_stateful_audit['eval_stateful_readout_gain_pos_last_minus_first']:+.6f}"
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
