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
except Exception:  # pragma: no cover
    _get_deq = None

get_deq: Any = _get_deq

ARCHITECTURE_CONTRACT = (
    "AIDEEN residual-coordinate DEQ contract: embed -> proposal P(x) -> "
    "DEQ over correction u where z = P(x) + u -> lm_head. No recurrent "
    "backend, no post-DEQ adapter, no memory between blocks. This file is a "
    "clean isolated test of proposal-centered fixed-point dynamics."
)


@dataclass
class ResidualDEQConfig:
    vocab_size: int = 256
    d_model: int = 128
    deq_iters: int = 8
    deq_tol: float = 1.0e-4
    deq_beta: float = 0.6
    deq_f_solver: str = "fixed_point_iter"
    deq_b_solver: str = "fixed_point_iter"
    mlp_mult: int = 4
    proposal_kernel_size: int = 3
    proposal_comm: str = "local_conv"
    proposal_scan_scale_init: float = -2.5
    proposal_kv_scale_init: float = -1.5
    refine_kernel_size: int = 3
    refine_lambda_init: float = -1.0
    refine_scale_init: float = -3.0
    refine_scale_mode: str = "scale_channel"
    dynamic_refine_scale: bool = False
    dynamic_refine_scale_range: float = 0.25
    core_comm: str = "fixed_causal_kv_context"
    core_kv_scale_init: float = -1.5
    core_h_combine: str = "branch_norm"
    proposal_aux_weight: float = 0.0
    proposal_only: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1.0e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt().to(dtype=x.dtype)
        return (x / rms) * self.weight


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


def make_random_batch(tokens: torch.Tensor, batch_size: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = tokens.numel() - seq_len - 1
    if max_start <= 0:
        raise ValueError("corpus is too small for seq_len")
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([tokens[i : i + seq_len] for i in starts]).to(device)
    y = torch.stack([tokens[i + 1 : i + seq_len + 1] for i in starts]).to(device)
    return x, y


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


def causal_depthwise(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    kernel = conv.kernel_size[0]
    out = conv(F.pad(x.transpose(1, 2), (kernel - 1, 0))).transpose(1, 2)
    return out[:, : x.shape[1], :]


def rms_normalize(x: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt().to(dtype=x.dtype)
    return x / rms


def causal_retention_scan(
    decay: torch.Tensor,
    write: torch.Tensor,
    mass_write: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    state = torch.zeros_like(write[:, 0, :])
    mass = torch.zeros_like(mass_write[:, 0, :])
    rows = []
    mass_rows = []
    for t in range(write.shape[1]):
        decay_t = decay[:, t, :] if decay.dim() == 3 else decay
        state = decay_t * state + write[:, t, :]
        mass = decay_t * mass + mass_write[:, t, :]
        rows.append(state)
        mass_rows.append(mass)
    return torch.stack(rows, dim=1), torch.stack(mass_rows, dim=1)


def reset_rows(state: Optional[torch.Tensor], reset_mask: torch.Tensor) -> Optional[torch.Tensor]:
    if state is None or not bool(reset_mask.any()):
        return state
    out = state.clone()
    out[reset_mask] = 0
    return out


class ProposalNetwork(nn.Module):
    def __init__(self, cfg: ResidualDEQConfig):
        super().__init__()
        d = cfg.d_model
        hidden = cfg.mlp_mult * d
        if cfg.proposal_comm not in ("local_conv", "scan_only", "local_plus_scan", "predictive_kv", "local_plus_predictive_kv"):
            raise ValueError(f"unknown proposal_comm={cfg.proposal_comm}")
        self.cfg = cfg
        self.norm = RMSNorm(d)
        self.conv = nn.Conv1d(d, d, kernel_size=max(1, cfg.proposal_kernel_size), groups=d, bias=False)
        self.point = nn.Linear(d, d, bias=False)
        self.time_mix_local = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.local_value = nn.Linear(d, d, bias=False)
        self.time_mix_k = nn.Parameter(torch.linspace(0.0, 1.0, d).view(1, 1, d))
        self.time_mix_v = nn.Parameter(torch.linspace(1.0, 0.0, d).view(1, 1, d))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.time_mix_a = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.kv_key = nn.Linear(d, d, bias=False)
        self.kv_value = nn.Linear(d, d, bias=False)
        self.kv_receptance = nn.Linear(d, d, bias=False)
        self.kv_decay_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.kv_decay_proj.weight)
        self.kv_branch_gate = nn.Linear(d, 2 * d, bias=True)
        nn.init.zeros_(self.kv_branch_gate.weight)
        nn.init.zeros_(self.kv_branch_gate.bias)
        self.kv_out = nn.Linear(d, d, bias=False)
        self.kv_decay_logit = nn.Parameter(torch.full((d,), 2.0))
        self.kv_scale_logit = nn.Parameter(torch.tensor(cfg.proposal_kv_scale_init))
        self.scan_key = nn.Linear(d, d, bias=False)
        self.scan_value = nn.Linear(d, d, bias=False)
        self.scan_receptance = nn.Linear(d, d, bias=False)
        self.scan_out = nn.Linear(d, d, bias=False)
        self.scan_decay_logit = nn.Parameter(torch.full((d,), 2.0))
        self.scan_scale_logit = nn.Parameter(torch.tensor(cfg.proposal_scan_scale_init))
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.out_norm = RMSNorm(d)
        self.last_stats: dict[str, float] = {}

    @staticmethod
    def shift_right(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        if x.shape[1] > 1:
            out[:, 1:, :] = x[:, :-1, :]
        return out

    def scan_read(self, x: torch.Tensor) -> torch.Tensor:
        k = F.softplus(self.scan_key(x))
        v = self.scan_value(x)
        r = torch.sigmoid(self.scan_receptance(x))
        decay = torch.sigmoid(self.scan_decay_logit).to(dtype=x.dtype).view(1, -1)
        read_state, read_mass = causal_retention_scan(decay, k * v, k)
        read = r * read_state / read_mass.abs().clamp_min(1.0e-6)
        return torch.sigmoid(self.scan_scale_logit) * self.scan_out(read)

    def predictive_kv_read(self, x: torch.Tensor) -> torch.Tensor:
        x_prev = self.shift_right(x)
        x_local = x * self.time_mix_local + x_prev * (1.0 - self.time_mix_local)
        local = torch.tanh(self.local_value(x_local))
        xk = x * self.time_mix_k + x_prev * (1.0 - self.time_mix_k)
        xv = x * self.time_mix_v + x_prev * (1.0 - self.time_mix_v)
        xr = x * self.time_mix_r + x_prev * (1.0 - self.time_mix_r)
        xa = x * self.time_mix_a + x_prev * (1.0 - self.time_mix_a)
        k = F.softplus(self.kv_key(xk))
        v = self.kv_value(xv)
        r = torch.sigmoid(self.kv_receptance(xr))
        decay_logits = self.kv_decay_logit.to(dtype=x.dtype).view(1, -1) + self.kv_decay_proj(xa)
        raw_decay = torch.sigmoid(decay_logits)
        decay = 0.10 + 0.85 * raw_decay
        read_state, read_mass = causal_retention_scan(decay, k * v, k)
        read = r * read_state / read_mass.abs().clamp_min(1.0e-6)
        gates = torch.sigmoid(self.kv_branch_gate(x))
        local_gate, read_gate = gates.chunk(2, dim=-1)
        mixed = local_gate * local + read_gate * read
        return torch.sigmoid(self.kv_scale_logit) * self.kv_out(mixed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        local = causal_depthwise(self.conv, xn)
        point = self.point(F.gelu(local))
        scan = torch.zeros_like(xn)
        if self.cfg.proposal_comm in ("scan_only", "local_plus_scan"):
            scan = self.scan_read(xn)
        kv = torch.zeros_like(xn)
        if self.cfg.proposal_comm in ("predictive_kv", "local_plus_predictive_kv"):
            kv = self.predictive_kv_read(xn)
        if self.cfg.proposal_comm == "scan_only":
            h = xn + scan
        elif self.cfg.proposal_comm == "predictive_kv":
            h = xn + kv
        elif self.cfg.proposal_comm == "local_plus_predictive_kv":
            h = xn + local + point + kv
        else:
            h = xn + local + point + scan
        raw = self.mlp(h)
        proposal = self.out_norm(h + raw)
        self.last_stats = {
            "proposal_local_rms": tensor_rms_float(local),
            "proposal_scan_rms": tensor_rms_float(scan),
            "proposal_scan_scale": tensor_mean_float(torch.sigmoid(self.scan_scale_logit)),
            "proposal_kv_rms": tensor_rms_float(kv),
            "proposal_kv_scale": tensor_mean_float(torch.sigmoid(self.kv_scale_logit)),
            "proposal_point_rms": tensor_rms_float(point),
            "proposal_h_rms": tensor_rms_float(h),
            "proposal_raw_delta_rms": tensor_rms_float(raw),
            "proposal_rms": tensor_rms_float(proposal),
        }
        return proposal


class ResidualCoordinateCore(nn.Module):
    def __init__(self, cfg: ResidualDEQConfig):
        super().__init__()
        d = cfg.d_model
        hidden = cfg.mlp_mult * d
        if cfg.core_comm not in (
            "none",
            "core_kv",
            "fixed_causal_kv_context",
        ):
            raise ValueError(f"unknown core_comm={cfg.core_comm}")
        if cfg.core_h_combine not in ("sum", "branch_norm"):
            raise ValueError(f"unknown core_h_combine={cfg.core_h_combine}")
        self.cfg = cfg
        self.norm_u = RMSNorm(d)
        self.norm_p = RMSNorm(d)
        self.norm_x = RMSNorm(d)
        self.u_conv = nn.Conv1d(d, d, kernel_size=max(1, cfg.refine_kernel_size), groups=d, bias=False)
        self.u_proj = nn.Linear(d, d, bias=False)
        self.p_proj = nn.Linear(d, d, bias=False)
        self.x_proj = nn.Linear(d, d, bias=False)
        self.refine_mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.lambda_logit = nn.Parameter(torch.tensor(cfg.refine_lambda_init))
        self.scale_logit = nn.Parameter(torch.tensor(cfg.refine_scale_init))
        self.dynamic_scale_proj = nn.Linear(d, d, bias=True)
        self.dynamic_token_scale_proj = nn.Linear(d, 1, bias=True)
        self.dynamic_channel_scale_proj = nn.Linear(d, d, bias=True)
        self.dynamic_lambda_proj = nn.Linear(d, d, bias=True)
        nn.init.zeros_(self.dynamic_scale_proj.weight)
        nn.init.zeros_(self.dynamic_scale_proj.bias)
        nn.init.zeros_(self.dynamic_token_scale_proj.weight)
        nn.init.zeros_(self.dynamic_token_scale_proj.bias)
        nn.init.zeros_(self.dynamic_channel_scale_proj.weight)
        nn.init.zeros_(self.dynamic_channel_scale_proj.bias)
        nn.init.zeros_(self.dynamic_lambda_proj.weight)
        nn.init.zeros_(self.dynamic_lambda_proj.bias)
        if cfg.core_comm in (
            "core_kv",
            "fixed_causal_kv_context",
        ):
            self.core_time_mix_k = nn.Parameter(torch.linspace(0.0, 1.0, d).view(1, 1, d))
            self.core_time_mix_v = nn.Parameter(torch.linspace(1.0, 0.0, d).view(1, 1, d))
            self.core_time_mix_r = nn.Parameter(torch.full((1, 1, d), 0.5))
            self.core_time_mix_a = nn.Parameter(torch.full((1, 1, d), 0.5))
            self.core_key = nn.Linear(d, d, bias=False)
            self.core_value = nn.Linear(d, d, bias=False)
            self.core_receptance = nn.Linear(d, d, bias=False)
            self.core_decay_proj = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.core_decay_proj.weight)
            self.core_out = nn.Linear(d, d, bias=False)
            self.core_decay_logit = nn.Parameter(torch.full((d,), 2.0))
            self.core_kv_scale_logit = nn.Parameter(torch.tensor(cfg.core_kv_scale_init))
        else:
            self.core_time_mix_k = None
            self.core_time_mix_v = None
            self.core_time_mix_r = None
            self.core_time_mix_a = None
            self.core_key = None
            self.core_value = None
            self.core_receptance = None
            self.core_decay_proj = None
            self.core_out = None
            self.core_decay_logit = None
            self.core_kv_scale_logit = None
        self.deq_beta = cfg.deq_beta
        self.last_stats: dict[str, float] = {}
        self.last_context_stats: dict[str, float] = {}

    @staticmethod
    def shift_right(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        if x.shape[1] > 1:
            out[:, 1:, :] = x[:, :-1, :]
        return out

    def core_kv_read_from(
        self,
        key_source: torch.Tensor,
        value_source: torch.Tensor,
        gate_source: Optional[torch.Tensor] = None,
        decay_source: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.core_key is None or self.core_value is None or self.core_receptance is None:
            return torch.zeros_like(key_source)
        gate_source = key_source if gate_source is None else gate_source
        decay_source = key_source if decay_source is None else decay_source
        key_prev = self.shift_right(key_source)
        value_prev = self.shift_right(value_source)
        gate_prev = self.shift_right(gate_source)
        decay_prev = self.shift_right(decay_source)
        xk = key_source * self.core_time_mix_k + key_prev * (1.0 - self.core_time_mix_k)
        xv = value_source * self.core_time_mix_v + value_prev * (1.0 - self.core_time_mix_v)
        xr = gate_source * self.core_time_mix_r + gate_prev * (1.0 - self.core_time_mix_r)
        xa = decay_source * self.core_time_mix_a + decay_prev * (1.0 - self.core_time_mix_a)
        k = F.softplus(self.core_key(xk))
        v = self.core_value(xv)
        r = torch.sigmoid(self.core_receptance(xr))
        decay_logits = self.core_decay_logit.to(dtype=key_source.dtype).view(1, -1) + self.core_decay_proj(xa)
        decay = 0.10 + 0.85 * torch.sigmoid(decay_logits)
        read_state, read_mass = causal_retention_scan(decay, k * v, k)
        read = r * read_state / read_mass.abs().clamp_min(1.0e-6)
        return torch.sigmoid(self.core_kv_scale_logit) * self.core_out(read)

    def core_kv_read(self, h: torch.Tensor) -> torch.Tensor:
        return self.core_kv_read_from(h, h)

    def bounded_factor(self, logits: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        scale_range = max(0.0, float(self.cfg.dynamic_refine_scale_range))
        factor = (1.0 - scale_range) + (2.0 * scale_range * torch.sigmoid(logits))
        return factor.to(dtype=reference.dtype)

    def precompute_context(self, proposal: torch.Tensor, x: torch.Tensor) -> Optional[torch.Tensor]:
        if self.cfg.core_comm not in (
            "fixed_causal_kv_context",
        ):
            self.last_context_stats = {}
            return None
        pn = self.norm_p(proposal)
        xn = self.norm_x(x)
        # One fixed causal read per block. It cannot see u_i, so it is cheaper
        # but less expressive than dynamic core_kv(h_i) inside every iteration.
        p_base = self.p_proj(pn)
        x_base = self.x_proj(xn)
        px_base = p_base + x_base
        context = self.core_kv_read(px_base)
        mode_id = 1.0
        self.last_context_stats = {
            "core_context_mode_id": mode_id,
            "core_context_p_base_rms": tensor_rms_float(p_base),
            "core_context_x_base_rms": tensor_rms_float(x_base),
            "core_context_px_base_rms": tensor_rms_float(px_base),
            "core_context_rms": tensor_rms_float(context),
        }
        return context

    def forward(
        self,
        u: torch.Tensor,
        proposal: torch.Tensor,
        x: torch.Tensor,
        *,
        precomputed_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        un = self.norm_u(u)
        pn = self.norm_p(proposal)
        xn = self.norm_x(x)
        u_local = causal_depthwise(self.u_conv, un)
        u_branch = self.u_proj(un + u_local)
        p_branch = self.p_proj(pn)
        x_branch = self.x_proj(xn)
        core_kv = torch.zeros_like(u_branch)
        h_raw = u_branch + p_branch + x_branch
        if self.cfg.core_comm == "core_kv":
            core_kv = self.core_kv_read(h_raw)
        elif self.cfg.core_comm in (
            "fixed_causal_kv_context",
        ) and precomputed_context is not None:
            core_kv = precomputed_context
        if self.cfg.core_h_combine == "branch_norm":
            h = (
                rms_normalize(u_branch)
                + rms_normalize(p_branch)
                + rms_normalize(x_branch)
                + rms_normalize(core_kv)
            )
        else:
            h = h_raw + core_kv
        raw = self.refine_mlp(h)
        raw_rms = raw.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-6).to(dtype=raw.dtype)
        direction = raw / raw_rms
        lam = torch.sigmoid(self.lambda_logit)
        base_scale = torch.sigmoid(self.scale_logit)
        scale_factor = torch.ones_like(raw)
        lambda_factor = torch.ones_like(raw)
        mode = "scale_full" if self.cfg.dynamic_refine_scale and self.cfg.refine_scale_mode == "static" else self.cfg.refine_scale_mode
        if mode == "scale_full":
            scale_factor = self.bounded_factor(self.dynamic_scale_proj(h), raw)
        elif mode == "scale_token":
            scale_factor = self.bounded_factor(self.dynamic_token_scale_proj(h), raw).expand_as(raw)
        elif mode == "scale_channel":
            channel_logits = self.dynamic_channel_scale_proj(h.mean(dim=1, keepdim=True))
            scale_factor = self.bounded_factor(channel_logits, raw).expand_as(raw)
        elif mode == "lambda_full":
            lambda_factor = self.bounded_factor(self.dynamic_lambda_proj(h), raw)
        elif mode == "lambda_scale_full":
            scale_factor = self.bounded_factor(self.dynamic_scale_proj(h), raw)
            lambda_factor = self.bounded_factor(self.dynamic_lambda_proj(h), raw)
        elif mode != "static":
            raise ValueError(f"unknown refine_scale_mode={mode}")
        scale = base_scale * scale_factor
        lam_eff = lam * lambda_factor
        candidate_u = lam_eff * u + scale * direction
        u_next = (1.0 - self.deq_beta) * u + self.deq_beta * candidate_u
        self.last_stats = {
            "u_rms": tensor_rms_float(u),
            "u_local_rms": tensor_rms_float(u_local),
            "h_u_branch_rms": tensor_rms_float(u_branch),
            "h_p_branch_rms": tensor_rms_float(p_branch),
            "h_x_branch_rms": tensor_rms_float(x_branch),
            "h_pre_context_rms": tensor_rms_float(h_raw),
            "h_combined_rms": tensor_rms_float(h),
            "h_u_p_cosine": tensor_cosine_mean_float(u_branch, p_branch),
            "h_u_x_cosine": tensor_cosine_mean_float(u_branch, x_branch),
            "h_u_c_cosine": tensor_cosine_mean_float(u_branch, core_kv),
            "h_p_x_cosine": tensor_cosine_mean_float(p_branch, x_branch),
            "core_kv_rms": tensor_rms_float(core_kv),
            "core_kv_scale": tensor_mean_float(torch.sigmoid(self.core_kv_scale_logit)) if self.core_kv_scale_logit is not None else 0.0,
            "refine_raw_rms": tensor_rms_float(raw),
            "refine_lambda": tensor_mean_float(lam),
            "refine_lambda_effective": tensor_mean_float(lam_eff),
            "refine_scale": tensor_mean_float(scale),
            "refine_base_scale": tensor_mean_float(base_scale),
            "dynamic_refine_scale_active": 0.0 if mode == "static" else 1.0,
            "dynamic_refine_scale_factor_mean": tensor_mean_float(scale_factor),
            "dynamic_refine_scale_factor_std": tensor_std_float(scale_factor),
            "dynamic_refine_scale_factor_min": tensor_min_float(scale_factor),
            "dynamic_refine_scale_factor_max": tensor_max_float(scale_factor),
            "dynamic_refine_lambda_factor_mean": tensor_mean_float(lambda_factor),
            "dynamic_refine_lambda_factor_std": tensor_std_float(lambda_factor),
            "dynamic_refine_lambda_factor_min": tensor_min_float(lambda_factor),
            "dynamic_refine_lambda_factor_max": tensor_max_float(lambda_factor),
            "candidate_u_rms": tensor_rms_float(candidate_u),
            "u_step_rms": tensor_rms_float(u_next - u),
        }
        self.last_stats.update(self.last_context_stats)
        return u_next


class ResidualDEQModel(nn.Module):
    def __init__(self, cfg: ResidualDEQConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.proposal = ProposalNetwork(cfg)
        self.core = ResidualCoordinateCore(cfg)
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

    def solve_u(
        self,
        proposal: torch.Tensor,
        x: torch.Tensor,
        u_prev: Optional[torch.Tensor],
        *,
        precomputed_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        u0 = torch.zeros_like(proposal) if u_prev is None else u_prev.detach()
        if self.cfg.proposal_only or self.cfg.deq_iters <= 0:
            return torch.zeros_like(proposal), u0, {"abs_lowest": float("nan"), "rel_lowest": float("nan"), "nstep": 0}

        def fixed_point_fn(u: torch.Tensor) -> torch.Tensor:
            return self.core(u, proposal, x, precomputed_context=precomputed_context)

        if self.deq is not None:
            u_out, info = self.deq(
                fixed_point_fn,
                u0,
                solver_kwargs={"f_max_iter": self.cfg.deq_iters, "f_tol": self.cfg.deq_tol},
            )
            u_star = u_out[-1] if isinstance(u_out, (list, tuple)) else u_out
            return u_star, u0, info

        u = u0
        abs_lowest = float("inf")
        rel_lowest = float("inf")
        for _ in range(self.cfg.deq_iters):
            u_next = fixed_point_fn(u)
            diff = u_next - u
            abs_err = diff.float().pow(2).mean().sqrt()
            rel_err = abs_err / u_next.float().pow(2).mean().sqrt().clamp_min(1.0e-6)
            abs_lowest = min(abs_lowest, float(abs_err.detach().cpu()))
            rel_lowest = min(rel_lowest, float(rel_err.detach().cpu()))
            u = u_next
        return u, u0, {"abs_lowest": abs_lowest, "rel_lowest": rel_lowest, "nstep": self.cfg.deq_iters}

    def forward(self, tokens: torch.Tensor, *, u_prev: Optional[torch.Tensor] = None, collect_stats: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        x = self.embed(tokens)
        p = self.proposal(x)
        precomputed_context = self.core.precompute_context(p, x)
        u_star, u0, info = self.solve_u(p, x, u_prev, precomputed_context=precomputed_context)
        z_star = p + u_star
        logits = self.lm_head(self.final_norm(z_star))
        proposal_logits = self.lm_head(self.final_norm(p))
        if not collect_stats:
            return logits, proposal_logits, z_star, u_star, {}
        with torch.no_grad():
            if self.cfg.proposal_only:
                residual_rms = float("nan")
            else:
                f_u = self.core(u_star, p, x, precomputed_context=precomputed_context)
                residual_rms = tensor_rms_float(f_u - u_star)
            stats = {
                "deq_abs_lowest": to_float(info.get("abs_lowest") if isinstance(info, dict) else None),
                "deq_rel_lowest": to_float(info.get("rel_lowest") if isinstance(info, dict) else None),
                "deq_nstep": to_float(info.get("nstep") if isinstance(info, dict) else self.cfg.deq_iters),
                "deq_residual_rms": residual_rms,
                "x_rms": tensor_rms_float(x),
                "proposal_rms": tensor_rms_float(p),
                "u0_rms": tensor_rms_float(u0),
                "u_star_rms": tensor_rms_float(u_star),
                "z_star_rms": tensor_rms_float(z_star),
                "u_to_proposal_ratio": tensor_rms_float(u_star) / max(tensor_rms_float(p), 1.0e-8),
                "z_star_proposal_cosine": tensor_cosine_mean_float(z_star, p),
            }
            stats.update(self.proposal.last_stats)
            stats.update(self.core.last_stats)
        return logits, proposal_logits, z_star, u_star, stats


def detach_state(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if x is None else x.detach()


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


def loss_and_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    out = {"loss": float(loss.detach().cpu()), "ppl": math.exp(min(float(loss.detach().cpu()), 20.0))}
    out.update(prediction_metrics(logits, targets))
    return out


@torch.no_grad()
def evaluate_random(model: ResidualDEQModel, tokens: torch.Tensor, *, batch_size: int, seq_len: int, steps: int, device: torch.device) -> dict:
    model.eval()
    total = 0.0
    proposal_total = 0.0
    count = 0
    metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    proposal_metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    for _ in range(max(1, steps)):
        x, y = make_random_batch(tokens, batch_size, seq_len, device)
        logits, proposal_logits, _, _, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        proposal_loss = F.cross_entropy(proposal_logits.reshape(-1, proposal_logits.shape[-1]), y.reshape(-1))
        total += float(loss.cpu())
        proposal_total += float(proposal_loss.cpu())
        count += 1
        metrics = prediction_metrics(logits, y)
        proposal_metrics = prediction_metrics(proposal_logits, y)
        for key in metric_sum:
            metric_sum[key] += metrics[key]
            proposal_metric_sum[key] += proposal_metrics[key]
    avg = total / max(1, count)
    proposal_avg = proposal_total / max(1, count)
    out = {
        "loss": avg,
        "ppl": math.exp(min(avg, 20.0)),
        "proposal_loss": proposal_avg,
        "proposal_ppl": math.exp(min(proposal_avg, 20.0)),
        "deq_gain": proposal_avg - avg,
    }
    out.update({key: value / max(1, count) for key, value in metric_sum.items()})
    out.update({f"proposal_{key}": value / max(1, count) for key, value in proposal_metric_sum.items()})
    model.train()
    return out


@torch.no_grad()
def evaluate_contiguous(model: ResidualDEQModel, tokens: torch.Tensor, *, batch_size: int, seq_len: int, steps: int, device: torch.device, seed: int) -> dict:
    model.eval()
    batcher = ContiguousStreamBatcher(tokens, batch_size, seq_len, device, seed=seed)
    u_state = None
    total = 0.0
    proposal_total = 0.0
    count = 0
    metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    proposal_metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    for _ in range(max(1, steps)):
        x, y, reset = batcher.next()
        u_state = reset_rows(u_state, reset)
        logits, proposal_logits, _, u_star, _ = model(x, u_prev=u_state)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        proposal_loss = F.cross_entropy(proposal_logits.reshape(-1, proposal_logits.shape[-1]), y.reshape(-1))
        total += float(loss.cpu())
        proposal_total += float(proposal_loss.cpu())
        count += 1
        metrics = prediction_metrics(logits, y)
        proposal_metrics = prediction_metrics(proposal_logits, y)
        for key in metric_sum:
            metric_sum[key] += metrics[key]
            proposal_metric_sum[key] += proposal_metrics[key]
        u_state = detach_state(u_star)
    avg = total / max(1, count)
    proposal_avg = proposal_total / max(1, count)
    out = {
        "loss": avg,
        "ppl": math.exp(min(avg, 20.0)),
        "proposal_loss": proposal_avg,
        "proposal_ppl": math.exp(min(proposal_avg, 20.0)),
        "deq_gain": proposal_avg - avg,
    }
    out.update({key: value / max(1, count) for key, value in metric_sum.items()})
    out.update({f"proposal_{key}": value / max(1, count) for key, value in proposal_metric_sum.items()})
    model.train()
    return out


def save_checkpoint(path: Path, *, model: nn.Module, opt: torch.optim.Optimizer, cfg: ResidualDEQConfig, step: int, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "config": asdict(cfg), "step": step, "args": vars(args)}, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="AIDEEN residual-coordinate DEQ trainer")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--deq-iters", type=int, default=8)
    parser.add_argument("--deq-beta", type=float, default=0.6)
    parser.add_argument(
        "--proposal-comm",
        choices=("local_conv", "scan_only", "local_plus_scan", "predictive_kv", "local_plus_predictive_kv"),
        default="local_conv",
    )
    parser.add_argument("--proposal-scan-scale-init", type=float, default=-2.5)
    parser.add_argument("--proposal-kv-scale-init", type=float, default=-1.5)
    parser.add_argument("--refine-lambda-init", type=float, default=-1.0)
    parser.add_argument("--refine-scale-init", type=float, default=-3.0)
    parser.add_argument(
        "--refine-scale-mode",
        choices=("static", "scale_full", "scale_token", "scale_channel", "lambda_full", "lambda_scale_full"),
        default="scale_channel",
        help="Correction modulation. scale_channel is the validated default; static is kept as a baseline ablation.",
    )
    parser.add_argument(
        "--dynamic-refine-scale",
        action="store_true",
        help="Legacy alias for --refine-scale-mode scale_full.",
    )
    parser.add_argument(
        "--dynamic-refine-scale-range",
        type=float,
        default=0.25,
        help="Dynamic scale factor range. 0.25 gives factor in [0.75, 1.25] at extremes.",
    )
    parser.add_argument("--core-comm", choices=("none", "core_kv", "fixed_causal_kv_context"), default="fixed_causal_kv_context")
    parser.add_argument("--core-kv-scale-init", type=float, default=-1.5)
    parser.add_argument(
        "--core-h-combine",
        choices=("sum", "branch_norm"),
        default="branch_norm",
        help="f_theta branch composition. branch_norm is the validated default; sum is kept as a baseline ablation.",
    )
    parser.add_argument("--proposal-aux-weight", type=float, default=0.0)
    parser.add_argument(
        "--proposal-only",
        action="store_true",
        help="Ablation: train/evaluate P(x) directly with u*=0 and no DEQ solve.",
    )
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument("--eval-stateful", action="store_true")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/aideen_residual_deq"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    all_tokens = load_byte_tokens(args.corpus)
    train_tokens, val_tokens = split_train_val(all_tokens, args.val_frac)
    cfg = ResidualDEQConfig(
        d_model=args.d_model,
        deq_iters=args.deq_iters,
        deq_beta=args.deq_beta,
        proposal_comm=args.proposal_comm,
        proposal_scan_scale_init=args.proposal_scan_scale_init,
        proposal_kv_scale_init=args.proposal_kv_scale_init,
        refine_lambda_init=args.refine_lambda_init,
        refine_scale_init=args.refine_scale_init,
        refine_scale_mode=args.refine_scale_mode,
        dynamic_refine_scale=args.dynamic_refine_scale,
        dynamic_refine_scale_range=args.dynamic_refine_scale_range,
        core_comm=args.core_comm,
        core_kv_scale_init=args.core_kv_scale_init,
        core_h_combine=args.core_h_combine,
        proposal_aux_weight=args.proposal_aux_weight,
        proposal_only=args.proposal_only,
    )
    model = ResidualDEQModel(cfg).to(device)
    with torch.no_grad():
        model(torch.zeros(1, 1, dtype=torch.long, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    params_total, params_trainable = parameter_counts(model)
    batcher = ContiguousStreamBatcher(train_tokens, args.batch_size, args.seq_len, device, seed=args.seed)

    print(
        "aideen_residual_deq_train "
        f"corpus={args.corpus} tokens={all_tokens.numel()} train_tokens={train_tokens.numel()} val_tokens={val_tokens.numel()} "
        f"device={device} params_total={params_total} params_trainable={params_trainable} "
        f"batch={args.batch_size} seq_len={args.seq_len} d_model={cfg.d_model} "
        f"deq_iters={cfg.deq_iters} deq_beta={cfg.deq_beta} deq_tol={cfg.deq_tol} "
        f"proposal_comm={cfg.proposal_comm} "
        f"proposal_scan_scale_init={cfg.proposal_scan_scale_init} "
        f"proposal_kv_scale_init={cfg.proposal_kv_scale_init} "
        f"refine_lambda_init={cfg.refine_lambda_init} refine_scale_init={cfg.refine_scale_init} "
        f"refine_scale_mode={cfg.refine_scale_mode} "
        f"dynamic_refine_scale={int(cfg.dynamic_refine_scale)} dynamic_refine_scale_range={cfg.dynamic_refine_scale_range} "
        f"core_comm={cfg.core_comm} core_kv_scale_init={cfg.core_kv_scale_init} core_h_combine={cfg.core_h_combine} "
        f"proposal_aux_weight={cfg.proposal_aux_weight} proposal_only={int(cfg.proposal_only)} "
        "backend=disabled memory=disabled post_deq_adapter=disabled"
    )
    print(ARCHITECTURE_CONTRACT)

    running = torch.zeros((), device=device)
    running_count = 0
    last_log_time = time.perf_counter()
    u_state = None
    best_val = None

    for step in range(1, args.steps + 1):
        collect_stats = step == 1 or step % args.log_every == 0
        x, y, reset = batcher.next()
        u_state = reset_rows(u_state, reset)
        logits, proposal_logits, z_star, u_star, stats = model(x, u_prev=u_state, collect_stats=collect_stats)
        main_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        proposal_aux_loss = F.cross_entropy(proposal_logits.reshape(-1, proposal_logits.shape[-1]), y.reshape(-1))
        deq_train_gain = float((proposal_aux_loss.detach() - main_loss.detach()).cpu())
        loss = main_loss + cfg.proposal_aux_weight * proposal_aux_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        u_state = detach_state(u_star)
        running = running + main_loss.detach()
        running_count += 1

        if collect_stats:
            elapsed = max(time.perf_counter() - last_log_time, 1.0e-6)
            tok_per_sec = running_count * args.batch_size * args.seq_len / elapsed
            avg_window_loss = float((running / max(1, running_count)).detach().cpu())
            metrics = prediction_metrics(logits.detach(), y)
            print(
                f"step={step} loss={float(main_loss.detach().cpu()):.4f} ppl_proxy={math.exp(min(float(main_loss.detach().cpu()), 20.0)):.2f} "
                f"avg_window_loss={avg_window_loss:.4f} proposal_aux_loss={float(proposal_aux_loss.detach().cpu()):.4f} "
                f"deq_train_gain={deq_train_gain:.6f} "
                f"total_loss={float(loss.detach().cpu()):.4f} grad_norm={float(torch.as_tensor(grad_norm).detach().cpu()):.4f} "
                f"deq_abs={stats.get('deq_abs_lowest', float('nan')):.6f} deq_rel={stats.get('deq_rel_lowest', float('nan')):.6f} "
                f"deq_nstep={stats.get('deq_nstep', float('nan')):.1f} deq_residual={stats.get('deq_residual_rms', float('nan')):.6f} "
                f"proposal_rms={stats.get('proposal_rms', 0.0):.6f} u_star_rms={stats.get('u_star_rms', 0.0):.6f} "
                f"z_star_rms={stats.get('z_star_rms', 0.0):.6f} u_to_proposal_ratio={stats.get('u_to_proposal_ratio', 0.0):.6f} "
                f"z_star_proposal_cosine={stats.get('z_star_proposal_cosine', 0.0):.6f} "
                f"proposal_local_rms={stats.get('proposal_local_rms', 0.0):.6f} "
                f"proposal_scan_rms={stats.get('proposal_scan_rms', 0.0):.6f} "
                f"proposal_scan_scale={stats.get('proposal_scan_scale', 0.0):.6f} "
                f"proposal_kv_rms={stats.get('proposal_kv_rms', 0.0):.6f} "
                f"proposal_kv_scale={stats.get('proposal_kv_scale', 0.0):.6f} "
                f"proposal_point_rms={stats.get('proposal_point_rms', 0.0):.6f} "
                f"proposal_h_rms={stats.get('proposal_h_rms', 0.0):.6f} "
                f"proposal_raw_delta_rms={stats.get('proposal_raw_delta_rms', 0.0):.6f} "
                f"u_local_rms={stats.get('u_local_rms', 0.0):.6f} "
                f"h_u_branch_rms={stats.get('h_u_branch_rms', 0.0):.6f} "
                f"h_p_branch_rms={stats.get('h_p_branch_rms', 0.0):.6f} "
                f"h_x_branch_rms={stats.get('h_x_branch_rms', 0.0):.6f} "
                f"h_pre_context_rms={stats.get('h_pre_context_rms', 0.0):.6f} "
                f"h_combined_rms={stats.get('h_combined_rms', 0.0):.6f} "
                f"h_u_p_cosine={stats.get('h_u_p_cosine', 0.0):.6f} "
                f"h_u_x_cosine={stats.get('h_u_x_cosine', 0.0):.6f} "
                f"h_u_c_cosine={stats.get('h_u_c_cosine', 0.0):.6f} "
                f"h_p_x_cosine={stats.get('h_p_x_cosine', 0.0):.6f} "
                f"core_kv_rms={stats.get('core_kv_rms', 0.0):.6f} core_kv_scale={stats.get('core_kv_scale', 0.0):.6f} "
                f"core_context_mode_id={stats.get('core_context_mode_id', 0.0):.1f} "
                f"core_context_p_base_rms={stats.get('core_context_p_base_rms', 0.0):.6f} "
                f"core_context_x_base_rms={stats.get('core_context_x_base_rms', 0.0):.6f} "
                f"core_context_px_base_rms={stats.get('core_context_px_base_rms', 0.0):.6f} "
                f"core_context_rms={stats.get('core_context_rms', 0.0):.6f} "
                f"refine_raw_rms={stats.get('refine_raw_rms', 0.0):.6f} "
                f"refine_lambda={stats.get('refine_lambda', 0.0):.6f} "
                f"refine_lambda_effective={stats.get('refine_lambda_effective', 0.0):.6f} "
                f"refine_base_scale={stats.get('refine_base_scale', 0.0):.6f} refine_scale={stats.get('refine_scale', 0.0):.6f} "
                f"dynamic_refine_scale_active={stats.get('dynamic_refine_scale_active', 0.0):.0f} "
                f"dynamic_refine_scale_factor_mean={stats.get('dynamic_refine_scale_factor_mean', 0.0):.6f} "
                f"dynamic_refine_scale_factor_std={stats.get('dynamic_refine_scale_factor_std', 0.0):.6f} "
                f"dynamic_refine_scale_factor_min={stats.get('dynamic_refine_scale_factor_min', 0.0):.6f} "
                f"dynamic_refine_scale_factor_max={stats.get('dynamic_refine_scale_factor_max', 0.0):.6f} "
                f"dynamic_refine_lambda_factor_mean={stats.get('dynamic_refine_lambda_factor_mean', 0.0):.6f} "
                f"dynamic_refine_lambda_factor_std={stats.get('dynamic_refine_lambda_factor_std', 0.0):.6f} "
                f"dynamic_refine_lambda_factor_min={stats.get('dynamic_refine_lambda_factor_min', 0.0):.6f} "
                f"dynamic_refine_lambda_factor_max={stats.get('dynamic_refine_lambda_factor_max', 0.0):.6f} "
                f"candidate_u_rms={stats.get('candidate_u_rms', 0.0):.6f} u_step_rms={stats.get('u_step_rms', 0.0):.6f} "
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
                f"eval_random_proposal_loss={random_eval['proposal_loss']:.4f} eval_random_deq_gain={random_eval['deq_gain']:.6f} "
                f"eval_random_top1={random_eval['top1']:.4f} eval_random_top5={random_eval['top5']:.4f} "
                f"eval_random_top10={random_eval['top10']:.4f} eval_random_target_prob={random_eval['target_prob']:.5f} "
                f"eval_random_proposal_target_prob={random_eval['proposal_target_prob']:.5f}"
            )
            current_val = random_eval["loss"]
            if args.eval_stateful:
                stateful_eval = evaluate_contiguous(model, val_tokens, batch_size=args.batch_size, seq_len=args.seq_len, steps=args.eval_steps, device=device, seed=args.seed + 1000)
                print(
                    f"eval_stateful step={step} loss={stateful_eval['loss']:.4f} ppl={stateful_eval['ppl']:.2f} "
                    f"proposal_loss={stateful_eval['proposal_loss']:.4f} deq_gain={stateful_eval['deq_gain']:.6f} "
                    f"eval_stateful_top1={stateful_eval['top1']:.4f} eval_stateful_top5={stateful_eval['top5']:.4f} "
                    f"eval_stateful_top10={stateful_eval['top10']:.4f} eval_stateful_target_prob={stateful_eval['target_prob']:.5f} "
                    f"eval_stateful_proposal_target_prob={stateful_eval['proposal_target_prob']:.5f}"
                )
                current_val = stateful_eval["loss"]
            if best_val is None or current_val < best_val:
                best_val = current_val
                if args.save_best:
                    save_checkpoint(args.out_dir / "best.pt", model=model, opt=opt, cfg=cfg, step=step, args=args)

        if args.save_every > 0 and step % args.save_every == 0:
            save_checkpoint(args.out_dir / f"step_{step}.pt", model=model, opt=opt, cfg=cfg, step=step, args=args)

    if best_val is not None:
        print(f"summary best_eval_loss={best_val:.4f}")


if __name__ == "__main__":
    main()
