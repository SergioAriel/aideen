from __future__ import annotations
import argparse
import math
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
    n_heads: int = 4
    mlp_mult: int = 4


@dataclass
class RWKVState:
    kv_state: torch.Tensor
    k_state: torch.Tensor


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

    def _shift_right(self, x: torch.Tensor) -> torch.Tensor:
        x_prev = torch.zeros_like(x)
        x_prev[:, 1:, :] = x[:, :-1, :]
        return x_prev

    def forward_block(
        self,
        z: torch.Tensor,
        state_in: Optional[RWKVState] = None,
        return_state: bool = False,
    ):
        zn = self.norm(z)
        z_prev = self._shift_right(zn)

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
            num_state = state_in.kv_state.to(device=z.device, dtype=z.dtype)
            den_state = state_in.k_state.to(device=z.device, dtype=z.dtype)

            expected_shape = (z.shape[0], z.shape[2])
            if tuple(num_state.shape) != expected_shape or tuple(den_state.shape) != expected_shape:
                raise ValueError(
                    "RWKVState tensors must have shape "
                    f"{expected_shape}, got kv={tuple(num_state.shape)} k={tuple(den_state.shape)}"
                )

        outs = []
        for i in range(z.shape[1]):
            num_state = decay * num_state + k[:, i, :] * v[:, i, :]
            den_state = decay * den_state + k[:, i, :]
            outs.append(r[:, i, :] * num_state / den_state.abs().clamp_min(1.0e-6))

        out = torch.stack(outs, dim=1)
        z_comm = self.out_norm(z + self.out_proj(out))

        if return_state:
            state_out = RWKVState(kv_state=num_state, k_state=den_state)
            return z_comm, state_out

        return z_comm

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward_block(z, state_in=None, return_state=False)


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

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        a_raw, b_raw, c_raw, gate_raw = self.in_proj(zn).chunk(4, dim=-1)

        base_decay = torch.sigmoid(self.base_decay_logit).to(dtype=z.dtype).view(1, -1)
        a = torch.sigmoid(a_raw) * base_decay
        b = torch.sigmoid(b_raw)
        c = torch.tanh(c_raw)
        gate = torch.sigmoid(gate_raw)

        state = torch.zeros(z.shape[0], z.shape[2], device=z.device, dtype=z.dtype)
        outs = []
        for i in range(z.shape[1]):
            state = a[:, i, :] * state + b[:, i, :] * c[:, i, :]
            outs.append(gate[:, i, :] * state)

        out = torch.stack(outs, dim=1)
        return self.out_norm(z + self.out_proj(out))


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

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        a_raw, b_raw, c_raw, gate_raw = self.in_proj(zn).chunk(4, dim=-1)

        base_decay = torch.sigmoid(self.base_decay_logit).to(dtype=z.dtype).view(1, 1, -1)
        a = (torch.sigmoid(a_raw) * base_decay).clamp(1.0e-4, 0.999)
        u = torch.sigmoid(b_raw) * torch.tanh(c_raw)
        gate = torch.sigmoid(gate_raw)

        prefix = torch.cumprod(a, dim=1)
        scan = torch.cumsum(u / prefix.clamp_min(1.0e-6), dim=1)
        state = prefix * scan

        out = gate * state
        return self.out_norm(z + self.out_proj(out))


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
    if cfg.comm == "rwkv_time_mix":
        return RWKVTimeMixCommunication(cfg)
    if cfg.comm == "selective_scan":
        return SelectiveScanCommunication(cfg)
    if cfg.comm == "parallel_selective_scan":
        return ParallelSelectiveScanCommunication(cfg)
    raise ValueError(f"unknown comm={cfg.comm}")


def communication_forward_block(
    communication: nn.Module,
    z: torch.Tensor,
    state_in: Optional[RWKVState] = None,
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

        hidden = cfg.d_model * cfg.mlp_mult
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, cfg.d_model),
        )

    def forward(
        self,
        z: torch.Tensor,
        x_b: torch.Tensor,
        frozen_state: Optional[RWKVState] = None,
    ) -> torch.Tensor:
        # Lugar exacto donde después va la comunicación entre tokens.
        z_comm = communication_forward_block(
            self.communication,
            z,
            state_in=frozen_state,
            return_state=False,
        )

        zn = self.norm_z(z_comm)
        xn = self.norm_x(x_b)

        h = self.z_proj(zn) + self.x_proj(xn)
        candidate = self.out_norm(h + self.mlp(h))

        # beta amortigua la actualización del punto fijo.
        return (1.0 - self.cfg.deq_beta) * z + self.cfg.deq_beta * candidate


class CleanDEQModel(nn.Module):
    def __init__(self, cfg: CleanDEQConfig):
        super().__init__()
        self.cfg = cfg

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.deq_core = CleanDEQCore(cfg)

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
        state_in: Optional[RWKVState],
        deq_warm_mode: str,
        warm_shift: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        z0 = build_deq_warm_start(
            x_b=x_b,
            z_prev=z_prev,
            mode=deq_warm_mode,
            shift=warm_shift,
        )
        frozen_state = state_in

        def fixed_point_fn(z: torch.Tensor) -> torch.Tensor:
            return self.deq_core(z, x_b, frozen_state=frozen_state)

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
        state_in: Optional[RWKVState] = None,
        deq_warm_mode: str = "none",
        warm_shift: int = 1,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[RWKVState], dict]:
        x_b = self.embed(tokens_b)

        z_star, z0, deq_info = self.deq_solve(
            x_b=x_b,
            z_prev=z_prev,
            state_in=state_in,
            deq_warm_mode=deq_warm_mode,
            warm_shift=warm_shift,
        )

        if return_state:
            _, state_out = communication_forward_block(
                self.deq_core.communication,
                z_star,
                state_in=state_in,
                return_state=True,
            )
        else:
            state_out = None

        logits = self.lm_head(self.final_norm(z_star))

        with torch.no_grad():
            f_z = self.deq_core(z_star, x_b, frozen_state=state_in)
            residual = f_z - z_star

        stats = {
            "deq_abs_lowest": to_float(deq_info.get("abs_lowest")),
            "deq_rel_lowest": to_float(deq_info.get("rel_lowest")),
            "deq_nstep": to_float(deq_info.get("nstep")),
            "deq_residual_rms": rms_float(residual),
            "z0_rms": rms_float(z0),
            "z_star_rms": rms_float(z_star),
            "x_rms": rms_float(x_b),
            "rwkv_state_kv_rms": rms_float(state_out.kv_state) if state_out is not None else 0.0,
            "rwkv_state_k_rms": rms_float(state_out.k_state) if state_out is not None else 0.0,
            "rwkv_state_ratio_rms": (
                rms_float(state_out.kv_state / state_out.k_state.abs().clamp_min(1.0e-6))
                if state_out is not None
                else 0.0
            ),
            "state_enabled": float(state_out is not None),
        }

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


def detach_rwkv_state(state: Optional[RWKVState]) -> Optional[RWKVState]:
    if state is None:
        return None
    return RWKVState(
        kv_state=state.kv_state.detach(),
        k_state=state.k_state.detach(),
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


def reset_rwkv_state_rows(
    state: Optional[RWKVState],
    reset_mask: Optional[torch.Tensor],
) -> Optional[RWKVState]:
    if state is None:
        return None
    if reset_mask is None or not bool(reset_mask.any()):
        return state

    mask = reset_mask.to(device=state.kv_state.device, dtype=torch.bool)
    kv = state.kv_state.clone()
    kk = state.k_state.clone()
    kv[mask] = 0
    kk[mask] = 0
    return RWKVState(kv_state=kv, k_state=kk)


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
    rwkv_stateful: bool,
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

    deq_state = None
    rwkv_state = None
    total = 0.0

    for _ in range(steps):
        x, y, reset_mask = batcher.next()

        deq_state = reset_deq_state_rows(deq_state, reset_mask)
        rwkv_state = reset_rwkv_state_rows(rwkv_state, reset_mask)

        logits, z_star, rwkv_state_out, _ = model(
            x,
            z_prev=deq_state,
            state_in=rwkv_state if rwkv_stateful else None,
            deq_warm_mode=deq_warm_mode,
            warm_shift=warm_shift,
            return_state=rwkv_stateful,
        )

        loss = F.cross_entropy(
            logits.view(-1, model.cfg.vocab_size),
            y.reshape(-1),
        )

        total += float(loss.cpu())

        deq_state = detach_deq_state(z_star) if deq_warm_mode != "none" else None
        rwkv_state = detach_rwkv_state(rwkv_state_out) if rwkv_stateful else None

    if was_training:
        model.train()

    avg = total / max(1, steps)
    ppl = float(torch.exp(torch.tensor(avg)).clamp(max=1.0e6))
    return avg, ppl


@torch.no_grad()
def generate(
    model: CleanDEQModel,
    prompt: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    context_len: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    rwkv_stateful: bool = False,
) -> torch.Tensor:
    was_training = model.training
    model.eval()

    generated = [int(v) for v in prompt.tolist()]
    rwkv_state = None
    next_logits = None

    if rwkv_stateful and generated:
        for start in range(0, len(generated), max(1, context_len)):
            prompt_block = torch.tensor(
                generated[start : start + max(1, context_len)],
                dtype=torch.long,
                device=device,
            ).view(1, -1)

            logits, _, rwkv_state_out, _ = model(
                prompt_block,
                z_prev=None,
                state_in=rwkv_state,
                deq_warm_mode="none",
                return_state=True,
            )
            rwkv_state = detach_rwkv_state(rwkv_state_out)
            next_logits = logits[:, -1, :]

    for _ in range(max_new_tokens):
        if rwkv_stateful:
            if next_logits is None:
                context = torch.tensor(
                    generated[-1:],
                    dtype=torch.long,
                    device=device,
                ).view(1, -1)
                logits, _, rwkv_state_out, _ = model(
                    context,
                    z_prev=None,
                    state_in=rwkv_state,
                    deq_warm_mode="none",
                    return_state=True,
                )
                rwkv_state = detach_rwkv_state(rwkv_state_out)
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

        if rwkv_stateful:
            context = torch.tensor([next_token], dtype=torch.long, device=device).view(1, -1)
            logits, _, rwkv_state_out, _ = model(
                context,
                z_prev=None,
                state_in=rwkv_state,
                deq_warm_mode="none",
                return_state=True,
            )
            rwkv_state = detach_rwkv_state(rwkv_state_out)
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
        "--comm",
        choices=(
            "identity",
            "gated_mlp",
            "causal_attn",
            "linear_attn",
            "gated_linear_attn",
            "parallel_retention",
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
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument("--eval-stateful", action="store_true")
    parser.add_argument("--rwkv-stateful", action="store_true")

    parser.add_argument("--generate-every", type=int, default=0)
    parser.add_argument("--generate-len", type=int, default=200)
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)

    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/clean_deq"))

    args = parser.parse_args()

    if args.rwkv_stateful and args.comm != "rwkv_time_mix":
        raise ValueError("--rwkv-stateful requires --comm rwkv_time_mix")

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
        n_heads=args.n_heads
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
        f"deq_warm_mode={args.deq_warm_mode} warm_shift={args.warm_shift} "
        f"rwkv_stateful={int(args.rwkv_stateful)}"
    )

    print(
        f"communication: {args.comm}; "
        f"no Mamba, rwkv_stateful={int(args.rwkv_stateful)}, no FPM"
    )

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
            state_reset_rate = 1.0 if args.rwkv_stateful else 0.0

        else:
            assert stream_batcher is not None
            x, y, reset_mask = stream_batcher.next()

            reset_rate = float(reset_mask.float().mean().cpu())
            deq_state = reset_deq_state_rows(deq_state, reset_mask)
            rwkv_state = reset_rwkv_state_rows(rwkv_state, reset_mask)
            state_reset_rate = reset_rate if args.rwkv_stateful else 0.0

        logits, z_star, rwkv_state_out, stats = model(
            x,
            z_prev=deq_state,
            state_in=rwkv_state if args.rwkv_stateful else None,
            deq_warm_mode=args.deq_warm_mode,
            warm_shift=args.warm_shift,
            return_state=args.rwkv_stateful,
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

        deq_state = (
            detach_deq_state(z_star)
            if args.batch_mode == "contiguous" and args.deq_warm_mode != "none"
            else None
        )
        rwkv_state = (
            detach_rwkv_state(rwkv_state_out)
            if args.batch_mode == "contiguous" and args.rwkv_stateful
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
                f"reset_rate={reset_rate:.3f} "
                f"state_reset_rate={state_reset_rate:.3f} "
                f"state_enabled={stats['state_enabled']:.0f} "
                f"rwkv_state_kv_rms={stats['rwkv_state_kv_rms']:.6f} "
                f"rwkv_state_k_rms={stats['rwkv_state_k_rms']:.6f} "
                f"rwkv_state_ratio_rms={stats['rwkv_state_ratio_rms']:.6f} "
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
                eval_stateful_loss, eval_stateful_ppl = evaluate_contiguous_streams(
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
                    rwkv_stateful=args.rwkv_stateful,
                )

                print(
                    f"eval_stateful step={step} "
                    f"loss={eval_stateful_loss:.4f} "
                    f"ppl={eval_stateful_ppl:.2f} "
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
                rwkv_stateful=args.rwkv_stateful,
            )

            text = bytes(out_tokens.tolist()).decode("utf-8", errors="replace")
            print(f"generate step={step} prompt={args.prompt!r}\n{text}")

        if args.save_every > 0 and step % args.save_every == 0:
            path = save_checkpoint(model, opt, cfg, args, step)
            print(f"checkpoint step={step} path={path}")


if __name__ == "__main__":
    main()
