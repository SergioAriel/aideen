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
    from torchdeq import get_deq as _get_deq
except Exception:  # pragma: no cover - optional dependency fallback
    _get_deq = None

get_deq: Any = _get_deq

AIDEEN_ARCHITECTURE_CONTRACT = (
    "AIDEEN lab DEQ-clean contract: embed -> DEQ(predictive_kv_mix + "
    "core_kv_readout) -> lm_head. Backend memory and the post-DEQ adapter are "
    "disabled by default in this lab phase so z_star/residual can be calibrated "
    "without recurrent readout rescue. Re-enable them only for explicit "
    "placement comparisons."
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


def make_random_batch(tokens: torch.Tensor, batch_size: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = tokens.numel() - seq_len - 1
    if max_start <= 0:
        raise ValueError("corpus is too small for seq_len")
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([tokens[i : i + seq_len] for i in starts]).to(device)
    y = torch.stack([tokens[i + 1 : i + seq_len + 1] for i in starts]).to(device)
    return x, y


class ContiguousStreamBatcher:
    def __init__(self, tokens: torch.Tensor, batch_size: int, seq_len: int, device: torch.device, seed: int = 0):
        self.tokens = tokens.cpu()
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.stream_advance = seq_len
        self.device = device
        self.token_count = int(tokens.numel())
        self.max_start = self.token_count - seq_len - 1
        if self.max_start <= 0:
            raise ValueError("corpus is too small for contiguous stream batching")
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        stride = max(1, self.max_start // batch_size)
        self.cursors = torch.tensor([min(b * stride, self.max_start) for b in range(batch_size)], dtype=torch.long)

    def _sample_start(self, row: int) -> int:
        random_start = int(torch.randint(0, self.max_start + 1, (1,), generator=self.generator))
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
            rows_x.append(self.tokens[cursor + local])
            rows_y.append(self.tokens[cursor + local + 1])
            self.cursors[b] += self.stream_advance
        return torch.stack(rows_x).to(self.device), torch.stack(rows_y).to(self.device), reset_mask.to(self.device)


# ============================================================
# Model config and utilities
# ============================================================


@dataclass
class AideenDefaultConfig:
    vocab_size: int = 256
    d_model: int = 128
    deq_iters: int = 8
    deq_tol: float = 1.0e-4
    deq_beta: float = 0.4
    deq_f_solver: str = "fixed_point_iter"
    deq_b_solver: str = "fixed_point_iter"
    mlp_mult: int = 4
    scan_chunk_size: int = 32
    n_heads: int = 4
    selective_kv_decay_init: float = 2.0
    selective_kv_decay_min: float = 0.10
    selective_kv_decay_max: float = 0.95
    selective_kv_output_scale_init: float = -1.0
    stateless_kv_output_scale_init: float = -1.5
    core_kv_readout_scale_init: float = -0.25
    post_adapter_scale_init: float = -2.0
    predictive_conv_scale_init: float = -1.5
    predictive_conv_kernel_size: int = 3
    state_scale: float = 0.05
    z_star_aux_weight: float = 0.025
    core_kv_mode: str = "separate"
    post_adapter_mode: str = "disabled"
    backend_mode: str = "disabled"


@dataclass
class SequenceState:
    kv_state: torch.Tensor
    k_state: torch.Tensor
    prev_zn: torch.Tensor


@dataclass
class PostDEQIO:
    z_for_logits: torch.Tensor
    z_readout: torch.Tensor
    z_readout_input: torch.Tensor
    state_out: Optional[SequenceState]
    readout_active: float
    writer_active: float
    backend_calls: float


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1.0e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt().to(dtype=x.dtype)
        return (x / rms) * self.weight


def tensor_rms_float(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return 0.0
    return float(x.detach().float().pow(2).mean().sqrt().cpu())


def tensor_mean_float(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return 0.0
    return float(x.detach().float().mean().cpu())


def tensor_std_float(x: torch.Tensor) -> float:
    if x.numel() <= 1:
        return 0.0
    return float(x.detach().float().std(unbiased=False).cpu())


def tensor_min_float(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return 0.0
    return float(x.detach().float().min().cpu())


def tensor_max_float(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return 0.0
    return float(x.detach().float().max().cpu())


def tensor_cosine_mean_float(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape or a.numel() == 0:
        return 0.0
    af = a.detach().float().reshape(-1, a.shape[-1])
    bf = b.detach().float().reshape(-1, b.shape[-1])
    return float(F.cosine_similarity(af, bf, dim=-1, eps=1.0e-8).mean().cpu())


def safe_ratio(num: float, den: float, eps: float = 1.0e-8) -> float:
    return float(num) / max(abs(float(den)), eps)


def to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return float("nan")
        return float(value.detach().float().reshape(-1)[0].cpu())
    try:
        return float(value)
    except Exception:
        return float("nan")


def state_tensor_to_b1d(x: torch.Tensor, *, batch: int, d_model: int, name: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = x.to(device=device, dtype=dtype)
    if x.dim() == 2:
        x = x[:, None, :]
    expected = (batch, 1, d_model)
    if tuple(x.shape) != expected:
        raise ValueError(f"{name} must have shape {expected} or {(batch, d_model)}, got {tuple(x.shape)}")
    return x


def state_tensor_to_bd(x: torch.Tensor, *, batch: int, d_model: int, name: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return state_tensor_to_b1d(x, batch=batch, d_model=d_model, name=name, device=device, dtype=dtype).squeeze(1)


def detach_deq_state(z_star: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if z_star is None else z_star.detach()


def detach_sequence_state(state: Optional[SequenceState]) -> Optional[SequenceState]:
    if state is None:
        return None
    return SequenceState(state.kv_state.detach(), state.k_state.detach(), state.prev_zn.detach())


def zero_like_sequence_state(state: SequenceState) -> SequenceState:
    return SequenceState(torch.zeros_like(state.kv_state), torch.zeros_like(state.k_state), torch.zeros_like(state.prev_zn))


def reset_deq_state_rows(state: Optional[torch.Tensor], reset_mask: torch.Tensor) -> Optional[torch.Tensor]:
    if state is None or not bool(reset_mask.any()):
        return state
    out = state.clone()
    out[reset_mask] = 0
    return out


def reset_sequence_state_rows(state: Optional[SequenceState], reset_mask: torch.Tensor) -> Optional[SequenceState]:
    if state is None or not bool(reset_mask.any()):
        return state
    kv = state.kv_state.clone()
    k = state.k_state.clone()
    prev = state.prev_zn.clone()
    kv[reset_mask] = 0
    k[reset_mask] = 0
    prev[reset_mask] = 0
    return SequenceState(kv, k, prev)


# ============================================================
# Default causal KV scan
# ============================================================


def selective_kv_scan_loop(
    a: torch.Tensor,
    kv_write: torch.Tensor,
    k_write: torch.Tensor,
    *,
    state_kv: Optional[torch.Tensor] = None,
    state_k: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, d_model = kv_write.shape
    kv = torch.zeros((bsz, d_model), device=kv_write.device, dtype=kv_write.dtype) if state_kv is None else state_kv
    k = torch.zeros((bsz, d_model), device=k_write.device, dtype=k_write.dtype) if state_k is None else state_k
    kv_rows = []
    k_rows = []
    for t in range(seq_len):
        at = a[:, t, :]
        kv = at * kv + kv_write[:, t, :]
        k = at * k + k_write[:, t, :]
        kv_rows.append(kv)
        k_rows.append(k)
    return torch.stack(kv_rows, dim=1), torch.stack(k_rows, dim=1), kv, k


def selective_kv_scan_chunked(
    a: torch.Tensor,
    kv_write: torch.Tensor,
    k_write: torch.Tensor,
    *,
    state_kv: Optional[torch.Tensor] = None,
    state_k: Optional[torch.Tensor] = None,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # The recurrence is still exact. Chunking bounds Python-loop memory pressure and
    # keeps the default implementation numerically simple until this is moved to a
    # dedicated parallel kernel.
    chunk_size = max(1, int(chunk_size))
    kv_chunks = []
    k_chunks = []
    kv = state_kv
    k = state_k
    for start in range(0, a.shape[1], chunk_size):
        end = min(a.shape[1], start + chunk_size)
        kv_seq, k_seq, kv, k = selective_kv_scan_loop(
            a[:, start:end, :],
            kv_write[:, start:end, :],
            k_write[:, start:end, :],
            state_kv=kv,
            state_k=k,
        )
        kv_chunks.append(kv_seq)
        k_chunks.append(k_seq)
    return torch.cat(kv_chunks, dim=1), torch.cat(k_chunks, dim=1), kv, k


# ============================================================
# Default communication/readout modules
# ============================================================


class PredictiveKVMixCommunication(nn.Module):
    def __init__(self, cfg: AideenDefaultConfig):
        super().__init__()
        d = cfg.d_model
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
        nn.init.zeros_(self.decay_proj.weight)
        self.branch_gate = nn.Linear(d, 2 * d, bias=True)
        nn.init.zeros_(self.branch_gate.weight)
        nn.init.zeros_(self.branch_gate.bias)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.base_decay_logit = nn.Parameter(torch.full((d,), cfg.selective_kv_decay_init))
        self.decay_min = cfg.selective_kv_decay_min
        self.decay_max = cfg.selective_kv_decay_max
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.stateless_kv_output_scale_init))
        self.scan_chunk_size = cfg.scan_chunk_size
        self.collect_stats = False
        self.last_stats = {}

    @staticmethod
    def _shift_right(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        if x.shape[1] > 1:
            out[:, 1:, :] = x[:, :-1, :]
        return out

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.norm(z)
        z_prev = self._shift_right(zn)
        x_local = zn * self.time_mix_local + z_prev * (1.0 - self.time_mix_local)
        local = torch.tanh(self.local_value(x_local))
        xk = zn * self.time_mix_k + z_prev * (1.0 - self.time_mix_k)
        xv = zn * self.time_mix_v + z_prev * (1.0 - self.time_mix_v)
        xr = zn * self.time_mix_r + z_prev * (1.0 - self.time_mix_r)
        xa = zn * self.time_mix_a + z_prev * (1.0 - self.time_mix_a)
        k = F.softplus(self.key(xk))
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))
        decay_logits = self.base_decay_logit.to(dtype=z.dtype).view(1, 1, -1) + self.decay_proj(xa)
        raw_decay = torch.sigmoid(decay_logits)
        a = self.decay_min + (self.decay_max - self.decay_min) * raw_decay
        kv_seq, k_seq, _, _ = selective_kv_scan_chunked(
            a.expand_as(k),
            k * v,
            k,
            chunk_size=self.scan_chunk_size,
        )
        read = r * kv_seq / k_seq.abs().clamp_min(1.0e-6)
        gates = torch.sigmoid(self.branch_gate(zn))
        local_gate, read_gate = gates.chunk(2, dim=-1)
        mixed = local_gate * local + read_gate * read
        projected = self.out_proj(mixed)
        scale = torch.sigmoid(self.output_scale_logit)
        delta = scale * projected
        if self.collect_stats:
            self.last_stats = {
                "comm_predictive_kv_decay_mean": tensor_mean_float(a),
                "comm_predictive_kv_write_mean": tensor_mean_float(k),
                "comm_predictive_kv_read_rms": tensor_rms_float(read),
                "comm_predictive_kv_delta_rms": tensor_rms_float(delta),
                "comm_predictive_kv_local_gate_mean": tensor_mean_float(local_gate),
                "comm_predictive_kv_read_gate_mean": tensor_mean_float(read_gate),
                "comm_predictive_kv_output_scale": tensor_mean_float(scale),
            }
        else:
            self.last_stats = {}
        return self.out_norm(z + delta)


class CoreKVReadout(PredictiveKVMixCommunication):
    def __init__(self, cfg: AideenDefaultConfig):
        super().__init__(cfg)
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.core_kv_readout_scale_init))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = super().forward(h)
        delta = out - h
        if self.collect_stats:
            self.last_stats = {
                key.replace("comm_predictive_kv_", "deq_core_kv_readout_"): value
                for key, value in self.last_stats.items()
            }
        return out, delta


class PredictiveKVPostDEQAdapter(PredictiveKVMixCommunication):
    def __init__(self, cfg: AideenDefaultConfig):
        super().__init__(cfg)
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.post_adapter_scale_init))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = super().forward(z)
        if self.collect_stats:
            self.last_stats = {
                key.replace("comm_predictive_kv_", "post_adapter_predictive_kv_"): value
                for key, value in self.last_stats.items()
            }
        return out


class SelectiveKVStateBackend(nn.Module):
    def __init__(self, cfg: AideenDefaultConfig):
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
        nn.init.zeros_(self.decay_proj.weight)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.base_decay_logit = nn.Parameter(torch.full((d,), cfg.selective_kv_decay_init))
        self.decay_min = cfg.selective_kv_decay_min
        self.decay_max = cfg.selective_kv_decay_max
        self.output_scale_logit = nn.Parameter(torch.tensor(cfg.selective_kv_output_scale_init))
        self.scan_chunk_size = cfg.scan_chunk_size
        self.collect_stats = False
        self.last_stats = {}

    def _prev(self, zn: torch.Tensor, state_in: Optional[SequenceState]) -> torch.Tensor:
        out = torch.zeros_like(zn)
        if state_in is not None:
            out[:, :1, :] = state_tensor_to_b1d(
                state_in.prev_zn,
                batch=zn.shape[0],
                d_model=zn.shape[2],
                name="selective_kv prev_zn",
                device=zn.device,
                dtype=zn.dtype,
            )
        if zn.shape[1] > 1:
            out[:, 1:, :] = zn[:, :-1, :]
        return out

    def forward(
        self,
        z: torch.Tensor,
        *,
        state_in: Optional[SequenceState] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[SequenceState]]:
        zn = self.norm(z)
        z_prev = self._prev(zn, state_in)
        xk = zn * self.time_mix_k + z_prev * (1.0 - self.time_mix_k)
        xv = zn * self.time_mix_v + z_prev * (1.0 - self.time_mix_v)
        xr = zn * self.time_mix_r + z_prev * (1.0 - self.time_mix_r)
        xa = zn * self.time_mix_a + z_prev * (1.0 - self.time_mix_a)
        k = F.softplus(self.key(xk))
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))
        decay_logits = self.base_decay_logit.to(dtype=z.dtype).view(1, 1, -1) + self.decay_proj(xa)
        raw_decay = torch.sigmoid(decay_logits)
        a = self.decay_min + (self.decay_max - self.decay_min) * raw_decay
        state_kv = None
        state_k = None
        if state_in is not None:
            state_kv = state_tensor_to_bd(state_in.kv_state, batch=z.shape[0], d_model=z.shape[2], name="selective_kv kv_state", device=z.device, dtype=z.dtype)
            state_k = state_tensor_to_bd(state_in.k_state, batch=z.shape[0], d_model=z.shape[2], name="selective_kv k_state", device=z.device, dtype=z.dtype)
        kv_seq, k_seq, kv_last, k_last = selective_kv_scan_chunked(
            a.expand_as(k),
            k * v,
            k,
            state_kv=state_kv,
            state_k=state_k,
            chunk_size=self.scan_chunk_size,
        )
        read = r * kv_seq / k_seq.abs().clamp_min(1.0e-6)
        projected = self.out_proj(read)
        scale = torch.sigmoid(self.output_scale_logit)
        out = self.out_norm(z + scale * projected)
        state_out = None
        if return_state:
            state_out = SequenceState(kv_last[:, None, :], k_last[:, None, :], zn[:, -1:, :])
        if self.collect_stats:
            ratio = kv_last / k_last.abs().clamp_min(1.0e-6)
            self.last_stats = {
                "selective_kv_decay_mean": tensor_mean_float(a),
                "selective_kv_decay_min": tensor_min_float(a),
                "selective_kv_decay_max": tensor_max_float(a),
                "selective_kv_write_mean": tensor_mean_float(k),
                "selective_kv_write_max": tensor_max_float(k),
                "selective_kv_receptance_mean": tensor_mean_float(r),
                "selective_kv_receptance_std": tensor_std_float(r),
                "selective_kv_read_rms": tensor_rms_float(read),
                "selective_kv_projected_rms": tensor_rms_float(projected),
                "selective_kv_delta_rms": tensor_rms_float(scale * projected),
                "selective_kv_output_scale": tensor_mean_float(scale),
                "selective_kv_k_state_mean": tensor_mean_float(k_last),
                "selective_kv_k_state_max": tensor_max_float(k_last),
                "selective_kv_state_ratio_rms": tensor_rms_float(ratio),
            }
        else:
            self.last_stats = {}
        return out, state_out

    def read_prev_state_only(
        self,
        z: torch.Tensor,
        state_in: Optional[SequenceState],
    ) -> torch.Tensor:
        if state_in is None:
            return z
        kv = state_tensor_to_b1d(state_in.kv_state, batch=z.shape[0], d_model=z.shape[2], name="prev_only kv", device=z.device, dtype=z.dtype)
        k = state_tensor_to_b1d(state_in.k_state, batch=z.shape[0], d_model=z.shape[2], name="prev_only k", device=z.device, dtype=z.dtype)
        read = kv / k.abs().clamp_min(1.0e-6)
        return self.out_norm(z + torch.sigmoid(self.output_scale_logit) * self.out_proj(read.expand_as(z)))


# ============================================================
# DEQ model
# ============================================================


class AideenDefaultCore(nn.Module):
    def __init__(self, cfg: AideenDefaultConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.communication = PredictiveKVMixCommunication(cfg)
        self.norm_z = RMSNorm(d)
        self.norm_x = RMSNorm(d)
        self.norm_state = RMSNorm(d)
        self.z_proj = nn.Linear(d, d, bias=False)
        self.x_proj = nn.Linear(d, d, bias=False)
        self.state_mod = nn.Linear(d, 3 * d, bias=True)
        nn.init.zeros_(self.state_mod.weight)
        nn.init.zeros_(self.state_mod.bias)
        hidden = cfg.mlp_mult * d
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.out_norm = RMSNorm(d)
        if cfg.core_kv_mode not in ("separate", "disabled", "shared_comm"):
            raise ValueError(f"unknown core_kv_mode={cfg.core_kv_mode}")
        self.core_kv_readout = None if cfg.core_kv_mode == "disabled" else CoreKVReadout(cfg)
        kernel = max(1, int(cfg.predictive_conv_kernel_size))
        self.predictive_conv = nn.Conv1d(d, d, kernel_size=kernel, groups=d, bias=False)
        self.predictive_conv_scale_logit = nn.Parameter(torch.tensor(cfg.predictive_conv_scale_init))
        self.deq_beta = cfg.deq_beta

    def apply_predictive_conv(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        kernel = self.predictive_conv.kernel_size[0]
        conv_in = h.transpose(1, 2)
        conv_out = self.predictive_conv(F.pad(conv_in, (kernel - 1, 0))).transpose(1, 2)
        conv_out = conv_out[:, : h.shape[1], :]
        delta = torch.sigmoid(self.predictive_conv_scale_logit) * conv_out
        return h + delta, delta

    def apply_core_kv_readout(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.core_kv_mode == "disabled":
            return h, torch.zeros_like(h)
        if self.cfg.core_kv_mode == "shared_comm":
            out = self.communication(h)
            return out, out - h
        if self.core_kv_readout is None:
            raise RuntimeError("core_kv_mode=separate requires core_kv_readout")
        return self.core_kv_readout(h)

    def forward(self, z: torch.Tensor, x_b: torch.Tensor, *, state_context: Optional[torch.Tensor]) -> torch.Tensor:
        z_comm = self.communication(z)
        z_part = self.z_proj(self.norm_z(z_comm))
        x_part = self.x_proj(self.norm_x(x_b))
        h = z_part + x_part
        if state_context is not None:
            z_mod, x_mod, shift = self.state_mod(self.norm_state(state_context)).chunk(3, dim=-1)
            z_gain = 1.0 + 0.1 * torch.tanh(z_mod)
            x_gain = 1.0 + 0.1 * torch.tanh(x_mod)
            h = z_gain * z_part + x_gain * x_part + 0.1 * torch.tanh(shift)
        h, _ = self.apply_core_kv_readout(h)
        h, _ = self.apply_predictive_conv(h)
        candidate = self.out_norm(h + self.mlp(h))
        return (1.0 - self.deq_beta) * z + self.deq_beta * candidate


class AideenDefaultModel(nn.Module):
    def __init__(self, cfg: AideenDefaultConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.post_adapter_mode not in ("separate", "disabled", "shared_comm"):
            raise ValueError(f"unknown post_adapter_mode={cfg.post_adapter_mode}")
        if cfg.backend_mode not in ("selective_kv", "disabled"):
            raise ValueError(f"unknown backend_mode={cfg.backend_mode}")
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.deq_core = AideenDefaultCore(cfg)
        self.post_deq_adapter = (
            PredictiveKVPostDEQAdapter(cfg)
            if cfg.post_adapter_mode == "separate"
            else None
        )
        self.state_backend = (
            SelectiveKVStateBackend(cfg)
            if cfg.backend_mode == "selective_kv"
            else None
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.deq = None
        if get_deq is not None and cfg.deq_iters > 0:
            self.deq = get_deq(
                f_solver=cfg.deq_f_solver,
                f_max_iter=cfg.deq_iters,
                f_tol=cfg.deq_tol,
                b_solver=cfg.deq_b_solver,
                b_max_iter=cfg.deq_iters,
                b_tol=cfg.deq_tol,
            )

    def _state_context(
        self,
        state_in: Optional[SequenceState],
        *,
        batch: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        scale: float,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if state_in is None:
            return None, None
        kv = state_tensor_to_b1d(state_in.kv_state, batch=batch, d_model=self.cfg.d_model, name="state_context kv", device=device, dtype=dtype)
        k = state_tensor_to_b1d(state_in.k_state, batch=batch, d_model=self.cfg.d_model, name="state_context k", device=device, dtype=dtype)
        read = kv / k.abs().clamp_min(1.0e-6)
        read = read / read.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-6).to(dtype=dtype)
        raw = read.expand(batch, seq_len, self.cfg.d_model)
        return raw, raw * scale

    def deq_solve(
        self,
        *,
        x_b: torch.Tensor,
        z_prev: Optional[torch.Tensor],
        state_context: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        z0 = torch.zeros_like(x_b) if z_prev is None else z_prev.detach()
        if self.cfg.deq_iters <= 0:
            return x_b, z0, {"abs_lowest": float("nan"), "rel_lowest": float("nan"), "nstep": 0, "bypass_active": 1.0}

        def fixed_point_fn(z: torch.Tensor) -> torch.Tensor:
            return self.deq_core(z, x_b, state_context=state_context)

        if self.deq is not None:
            z_out, info = self.deq(
                fixed_point_fn,
                z0,
                solver_kwargs={"f_max_iter": self.cfg.deq_iters, "f_tol": self.cfg.deq_tol},
            )
            z_star = z_out[-1] if isinstance(z_out, (list, tuple)) else z_out
            return z_star, z0, info

        z = z0
        abs_lowest = float("inf")
        rel_lowest = float("inf")
        for _ in range(self.cfg.deq_iters):
            z_next = fixed_point_fn(z)
            diff = z_next - z
            abs_err = diff.float().pow(2).mean().sqrt()
            rel_err = abs_err / z_next.float().pow(2).mean().sqrt().clamp_min(1.0e-6)
            abs_lowest = min(abs_lowest, float(abs_err.detach().cpu()))
            rel_lowest = min(rel_lowest, float(rel_err.detach().cpu()))
            z = z_next
        return z, z0, {"abs_lowest": abs_lowest, "rel_lowest": rel_lowest, "nstep": self.cfg.deq_iters, "bypass_active": 0.0}

    def forward(
        self,
        tokens_b: torch.Tensor,
        *,
        z_prev: Optional[torch.Tensor] = None,
        state_in: Optional[SequenceState] = None,
        return_state: bool = False,
        collect_stats: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[SequenceState], dict]:
        self.deq_core.communication.collect_stats = collect_stats
        if self.deq_core.core_kv_readout is not None:
            self.deq_core.core_kv_readout.collect_stats = collect_stats
        if self.post_deq_adapter is not None:
            self.post_deq_adapter.collect_stats = collect_stats
        if self.state_backend is not None:
            self.state_backend.collect_stats = collect_stats
        x_b = self.embed(tokens_b)
        state_context_raw, state_context = self._state_context(
            state_in,
            batch=tokens_b.shape[0],
            seq_len=tokens_b.shape[1],
            device=x_b.device,
            dtype=x_b.dtype,
            scale=self.cfg.state_scale,
        )
        z_star, z0, deq_info = self.deq_solve(x_b=x_b, z_prev=z_prev, state_context=state_context)
        if self.cfg.post_adapter_mode == "disabled":
            z_readout_input = z_star
        elif self.cfg.post_adapter_mode == "shared_comm":
            z_readout_input = self.deq_core.communication(z_star)
        else:
            if self.post_deq_adapter is None:
                raise RuntimeError("post_adapter_mode=separate requires post_deq_adapter")
            z_readout_input = self.post_deq_adapter(z_star)
        if self.state_backend is None:
            z_readout = z_readout_input
            state_out = None
        else:
            z_readout, state_out = self.state_backend(
                z_readout_input,
                state_in=state_in,
                return_state=return_state,
            )
        logits = self.lm_head(self.final_norm(z_readout))
        if not collect_stats:
            return logits, z_star, state_out, {}
        with torch.no_grad():
            f_z = self.deq_core(z_star, x_b, state_context=state_context)
            residual = f_z - z_star
            z_comm = self.deq_core.communication(z_star)
            post_adapter_delta = z_readout_input - z_star
            post_backend_delta = z_readout - z_readout_input
            state_context_rms = tensor_rms_float(state_context) if state_context is not None else 0.0
            stats = {
                "deq_abs_lowest": to_float(deq_info.get("abs_lowest") if isinstance(deq_info, dict) else None),
                "deq_rel_lowest": to_float(deq_info.get("rel_lowest") if isinstance(deq_info, dict) else None),
                "deq_nstep": to_float(deq_info.get("nstep") if isinstance(deq_info, dict) else self.cfg.deq_iters),
                "deq_residual_rms": tensor_rms_float(residual),
                "z0_rms": tensor_rms_float(z0),
                "z_star_rms": tensor_rms_float(z_star),
                "x_rms": tensor_rms_float(x_b),
                "z_star_x_cosine": tensor_cosine_mean_float(z_star, x_b),
                "z_star_comm_cosine": tensor_cosine_mean_float(z_star, z_comm),
                "path_state_raw_context_rms": tensor_rms_float(state_context_raw) if state_context_raw is not None else 0.0,
                "path_state_scaled_context_rms": state_context_rms,
                "path_deq_comm_delta_rms": tensor_rms_float(z_comm - z_star),
                "path_post_adapter_delta_rms": tensor_rms_float(post_adapter_delta),
                "path_post_backend_delta_rms": tensor_rms_float(post_backend_delta),
                "path_post_deq_readout_total_delta_to_z_star": safe_ratio(tensor_rms_float(z_readout - z_star), tensor_rms_float(z_star)),
                "state_value_rms": tensor_rms_float(state_out.kv_state) if state_out is not None else 0.0,
                "state_den_rms": tensor_rms_float(state_out.k_state) if state_out is not None else 0.0,
                "state_prev_zn_rms": tensor_rms_float(state_out.prev_zn) if state_out is not None else 0.0,
                "state_ratio_rms": tensor_rms_float(state_out.kv_state / state_out.k_state.abs().clamp_min(1.0e-6)) if state_out is not None else 0.0,
                "state_enabled": float(state_out is not None),
                "scan_count_deq_per_iter": 1.0 + float(self.cfg.core_kv_mode != "disabled"),
                "scan_count_deq_total": float(self.cfg.deq_iters)
                * (1.0 + float(self.cfg.core_kv_mode != "disabled")),
                "scan_count_post_adapter": float(self.cfg.post_adapter_mode != "disabled"),
                "scan_count_backend": float(self.state_backend is not None),
                "scan_count_train_forward_expected": (
                    float(self.cfg.deq_iters)
                    * (1.0 + float(self.cfg.core_kv_mode != "disabled"))
                    + float(self.cfg.post_adapter_mode != "disabled")
                    + float(self.state_backend is not None)
                ),
            }
            modules = [self.deq_core.communication]
            if self.state_backend is not None:
                modules.append(self.state_backend)
            if self.deq_core.core_kv_readout is not None:
                modules.append(self.deq_core.core_kv_readout)
            if self.post_deq_adapter is not None:
                modules.append(self.post_deq_adapter)
            for module in modules:
                stats.update(getattr(module, "last_stats", {}))
        return logits, z_star, state_out, stats


# ============================================================
# Eval / generation / checkpoints
# ============================================================


def parameter_counts(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def prediction_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    with torch.no_grad():
        probs = F.softmax(logits, dim=-1)
        target_probs = probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        top = torch.topk(logits, k=min(10, logits.shape[-1]), dim=-1).indices
        top1 = (top[..., :1] == targets.unsqueeze(-1)).any(dim=-1).float().mean()
        top5 = (top[..., : min(5, top.shape[-1])] == targets.unsqueeze(-1)).any(dim=-1).float().mean()
        top10 = (top == targets.unsqueeze(-1)).any(dim=-1).float().mean()
        return {
            "top1": float(top1.cpu()),
            "top5": float(top5.cpu()),
            "top10": float(top10.cpu()),
            "target_prob": float(target_probs.mean().cpu()),
        }


@torch.no_grad()
def evaluate_random(model: AideenDefaultModel, tokens: torch.Tensor, *, batch_size: int, seq_len: int, steps: int, device: torch.device) -> dict:
    model.eval()
    total = 0.0
    count = 0
    metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    for _ in range(max(1, steps)):
        x, y = make_random_batch(tokens, batch_size, seq_len, device)
        logits, _, _, _ = model(x, return_state=False)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        total += float(loss.cpu())
        count += 1
        metrics = prediction_metrics(logits, y)
        for key in metric_sum:
            metric_sum[key] += metrics[key]
    avg = total / max(1, count)
    out = {"loss": avg, "ppl": math.exp(min(avg, 20.0))}
    out.update({key: value / max(1, count) for key, value in metric_sum.items()})
    model.train()
    return out


@torch.no_grad()
def evaluate_stateful(model: AideenDefaultModel, tokens: torch.Tensor, *, batch_size: int, seq_len: int, steps: int, device: torch.device, seed: int) -> dict:
    model.eval()
    batcher = ContiguousStreamBatcher(tokens, batch_size, seq_len, device, seed=seed)
    deq_state = None
    seq_state = None
    total = 0.0
    without_total = 0.0
    count = 0
    for _ in range(max(1, steps)):
        x, y, reset_mask = batcher.next()
        deq_state = reset_deq_state_rows(deq_state, reset_mask)
        seq_state = reset_sequence_state_rows(seq_state, reset_mask)
        logits, z_star, state_out, _ = model(x, z_prev=deq_state, state_in=seq_state, return_state=True)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        z_logits = model.lm_head(model.final_norm(z_star))
        without = F.cross_entropy(z_logits.reshape(-1, z_logits.shape[-1]), y.reshape(-1))
        total += float(loss.cpu())
        without_total += float(without.cpu())
        count += 1
        deq_state = detach_deq_state(z_star)
        seq_state = detach_sequence_state(state_out)
    avg = total / max(1, count)
    without_avg = without_total / max(1, count)
    model.train()
    return {
        "loss": avg,
        "ppl": math.exp(min(avg, 20.0)),
        "without_readout_loss": without_avg,
        "readout_loss_gain": without_avg - avg,
    }


@torch.no_grad()
def generate(model: AideenDefaultModel, prompt: str, *, max_new_tokens: int, device: torch.device, temperature: float = 1.0, top_k: int = 0) -> str:
    model.eval()
    data = list(prompt.encode("utf-8", errors="ignore")) or [0]
    deq_state = None
    seq_state = None
    if len(data) > 1:
        for token in data[:-1]:
            x = torch.tensor([[token]], dtype=torch.long, device=device)
            _, z_star, state_out, _ = model(x, z_prev=deq_state, state_in=seq_state, return_state=True)
            deq_state = detach_deq_state(z_star)
            seq_state = detach_sequence_state(state_out)
    current = torch.tensor([[data[-1]]], dtype=torch.long, device=device)
    out = data[:]
    for _ in range(max_new_tokens):
        logits, z_star, state_out, _ = model(current, z_prev=deq_state, state_in=seq_state, return_state=True)
        next_logits = logits[:, -1, :] / max(temperature, 1.0e-6)
        if top_k and top_k > 0:
            values, indices = torch.topk(next_logits, k=min(top_k, next_logits.shape[-1]))
            probs = F.softmax(values, dim=-1)
            next_token = indices.gather(-1, torch.multinomial(probs, num_samples=1))
        else:
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        token = int(next_token.item())
        out.append(token)
        current = next_token.to(dtype=torch.long)
        deq_state = detach_deq_state(z_star)
        seq_state = detach_sequence_state(state_out)
    model.train()
    return bytes(out).decode("utf-8", errors="replace")


def save_checkpoint(path: Path, *, model: nn.Module, opt: torch.optim.Optimizer, cfg: AideenDefaultConfig, step: int, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg), "step": step, "args": vars(args)}, path)


# ============================================================
# CLI
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="AIDEEN default DEQ trainer")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument("--eval-stateful", action="store_true")
    parser.add_argument(
        "--core-kv-mode",
        choices=("separate", "disabled", "shared_comm"),
        default="separate",
        help=(
            "Lab-only scan ablation. separate is the default core KV readout; "
            "disabled removes the second intra-DEQ scan; shared_comm reuses "
            "the intra-DEQ communication operator on h instead of a separate "
            "core KV module."
        ),
    )
    parser.add_argument(
        "--post-adapter-mode",
        choices=("separate", "disabled", "shared_comm"),
        default="disabled",
        help=(
            "Lab-only scan ablation. disabled is the DEQ-clean lab default and "
            "feeds z_star directly forward; separate restores the predictive KV "
            "post-DEQ adapter; "
            "shared_comm applies the intra-DEQ communication operator to z_star "
            "instead of a separate post adapter."
        ),
    )
    parser.add_argument(
        "--backend-output-scale-init",
        type=float,
        default=-1.0,
        help=(
            "Lab-only backend readout calibration. Default -1.0 matches the "
            "current selective_kv backend. Use with --post-adapter-mode disabled "
            "to test whether the backend can read z_star directly without a "
            "separate post-DEQ adapter."
        ),
    )
    parser.add_argument(
        "--backend-mode",
        choices=("selective_kv", "disabled"),
        default="disabled",
        help=(
            "Lab-only backend ablation. disabled is the DEQ-clean lab default; "
            "selective_kv restores recurrent read/write backend memory."
        ),
    )
    parser.add_argument("--generate-every", type=int, default=0)
    parser.add_argument("--generate-len", type=int, default=200)
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/aideen_default"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    all_tokens = load_byte_tokens(args.corpus)
    train_tokens, val_tokens = split_train_val(all_tokens, args.val_frac)
    cfg = AideenDefaultConfig(
        core_kv_mode=args.core_kv_mode,
        post_adapter_mode=args.post_adapter_mode,
        selective_kv_output_scale_init=args.backend_output_scale_init,
        backend_mode=args.backend_mode,
    )
    model = AideenDefaultModel(cfg).to(device)
    with torch.no_grad():
        model(torch.zeros(1, 1, dtype=torch.long, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    params_total, params_trainable = parameter_counts(model)
    batcher = ContiguousStreamBatcher(train_tokens, args.batch_size, args.seq_len, device, seed=args.seed)

    print(
        "aideen_default_train "
        f"corpus={args.corpus} tokens={all_tokens.numel()} train_tokens={train_tokens.numel()} val_tokens={val_tokens.numel()} "
        f"device={device} params_total={params_total} params_trainable={params_trainable} "
        f"batch={args.batch_size} seq_len={args.seq_len} batch_mode=contiguous stream_advance={args.seq_len} "
        f"d_model={cfg.d_model} deq_iters={cfg.deq_iters} deq_beta={cfg.deq_beta} deq_tol={cfg.deq_tol} "
        f"comm=predictive_kv_mix state_backend={cfg.backend_mode} state_context_mode=film "
        f"state_output_mode={'read_and_write' if cfg.backend_mode == 'selective_kv' else 'none'} "
        f"post_deq_input={'adapter' if cfg.post_adapter_mode != 'disabled' else 'z_star'} "
        f"post_deq_adapter={cfg.post_adapter_mode} core_kv_mode={cfg.core_kv_mode} "
        f"post_adapter_mode={cfg.post_adapter_mode} "
        f"backend_mode={cfg.backend_mode} "
        f"scan_impl=chunked scan_chunk_size={cfg.scan_chunk_size} state_scale={cfg.state_scale} "
        f"backend_output_scale_init={cfg.selective_kv_output_scale_init} "
        f"z_star_aux_weight={cfg.z_star_aux_weight} selective_kv_decay_mode=logit_mod "
        f"selective_kv_decay_min={cfg.selective_kv_decay_min} selective_kv_decay_max={cfg.selective_kv_decay_max}"
    )
    print(AIDEEN_ARCHITECTURE_CONTRACT)

    running = torch.zeros((), device=device)
    running_count = 0
    last_log_time = time.perf_counter()
    deq_state = None
    seq_state = None
    best_val = None

    for step in range(1, args.steps + 1):
        collect_stats = step == 1 or step % args.log_every == 0
        x, y, reset_mask = batcher.next()
        deq_state = reset_deq_state_rows(deq_state, reset_mask)
        seq_state = reset_sequence_state_rows(seq_state, reset_mask)
        logits, z_star, state_out, stats = model(x, z_prev=deq_state, state_in=seq_state, return_state=True, collect_stats=collect_stats)
        main_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        z_star_logits = model.lm_head(model.final_norm(z_star))
        z_star_aux_loss = F.cross_entropy(z_star_logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss = main_loss + cfg.z_star_aux_weight * z_star_aux_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        deq_state = detach_deq_state(z_star)
        seq_state = detach_sequence_state(state_out)
        running = running + main_loss.detach()
        running_count += 1

        if collect_stats:
            elapsed = max(time.perf_counter() - last_log_time, 1.0e-6)
            tok_per_sec = running_count * args.batch_size * args.seq_len / elapsed
            avg_window_loss = float((running / max(1, running_count)).detach().cpu())
            metrics = prediction_metrics(logits.detach(), y)
            print(
                f"step={step} loss={float(main_loss.detach().cpu()):.4f} ppl_proxy={math.exp(min(float(main_loss.detach().cpu()), 20.0)):.2f} "
                f"avg_window_loss={avg_window_loss:.4f} main_loss={float(main_loss.detach().cpu()):.4f} "
                f"z_star_aux_loss={float(z_star_aux_loss.detach().cpu()):.4f} total_loss={float(loss.detach().cpu()):.4f} "
                f"grad_norm={float(torch.as_tensor(grad_norm).detach().cpu()):.4f} "
                f"deq_abs={stats.get('deq_abs_lowest', float('nan')):.6f} deq_rel={stats.get('deq_rel_lowest', float('nan')):.6f} "
                f"deq_nstep={stats.get('deq_nstep', float('nan')):.1f} deq_residual={stats.get('deq_residual_rms', float('nan')):.6f} "
                f"z0_rms={stats.get('z0_rms', 0.0):.6f} z_star_rms={stats.get('z_star_rms', 0.0):.6f} x_rms={stats.get('x_rms', 0.0):.6f} "
                f"state_enabled={int(stats.get('state_enabled', 0.0))} state_value_rms={stats.get('state_value_rms', 0.0):.6f} "
                f"state_den_rms={stats.get('state_den_rms', 0.0):.6f} state_ratio_rms={stats.get('state_ratio_rms', 0.0):.6f} "
                f"path_deq_comm_delta_rms={stats.get('path_deq_comm_delta_rms', 0.0):.6f} "
                f"path_post_adapter_delta_rms={stats.get('path_post_adapter_delta_rms', 0.0):.6f} "
                f"path_post_backend_delta_rms={stats.get('path_post_backend_delta_rms', 0.0):.6f} "
                f"core_kv_mode={cfg.core_kv_mode} post_adapter_mode={cfg.post_adapter_mode} "
                f"scan_count_expected={stats.get('scan_count_train_forward_expected', 0.0):.1f} "
                f"top1={metrics['top1']:.4f} top5={metrics['top5']:.4f} top10={metrics['top10']:.4f} "
                f"target_prob={metrics['target_prob']:.5f} tok_per_sec={tok_per_sec:.1f}"
            )
            running.zero_()
            running_count = 0
            last_log_time = time.perf_counter()

        if args.eval_every > 0 and step % args.eval_every == 0:
            random_eval = evaluate_random(model, val_tokens, batch_size=args.batch_size, seq_len=args.seq_len, steps=args.eval_steps, device=device)
            print(
                f"eval step={step} eval_random_loss={random_eval['loss']:.4f} eval_random_ppl={random_eval['ppl']:.2f} "
                f"eval_random_top1={random_eval['top1']:.4f} eval_random_top5={random_eval['top5']:.4f} "
                f"eval_random_top10={random_eval['top10']:.4f} eval_random_target_prob={random_eval['target_prob']:.5f}"
            )
            if args.eval_stateful:
                stateful_eval = evaluate_stateful(model, val_tokens, batch_size=args.batch_size, seq_len=args.seq_len, steps=args.eval_steps, device=device, seed=args.seed + 1000)
                print(
                    f"eval_stateful step={step} loss={stateful_eval['loss']:.4f} ppl={stateful_eval['ppl']:.2f} "
                    f"without_readout_loss={stateful_eval['without_readout_loss']:.4f} "
                    f"readout_loss_gain={stateful_eval['readout_loss_gain']:.6f}"
                )
                current_val = stateful_eval["loss"]
            else:
                current_val = random_eval["loss"]
            if best_val is None or current_val < best_val:
                best_val = current_val
                if args.save_best:
                    save_checkpoint(args.out_dir / "best.pt", model=model, opt=opt, cfg=cfg, step=step, args=args)

        if args.generate_every > 0 and step % args.generate_every == 0:
            sample = generate(model, args.prompt, max_new_tokens=args.generate_len, device=device, temperature=args.temperature, top_k=args.top_k)
            print(f"sample step={step}\n{sample}\n---")

        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(args.out_dir / f"step_{step}.pt", model=model, opt=opt, cfg=cfg, step=step, args=args)

    if best_val is not None:
        print(f"summary best_eval_loss={best_val:.4f}")


if __name__ == "__main__":
    main()
