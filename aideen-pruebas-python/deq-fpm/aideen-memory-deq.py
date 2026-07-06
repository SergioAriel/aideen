from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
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
    "AIDEEN memory-DEQ lab: embed -> proposal P(x) -> fixed causal KV context C(P,x) -> "
    "DEQ over joint state [u, m_seq]. m_seq is a causal recurrent memory trajectory "
    "computed inside f_theta from the previous persistent memory boundary and current u; "
    "persistent memory is exported once from m_seq* after convergence."
)


@dataclass
class AideenConfig:
    vocab_size: int = 256
    d_model: int = 128
    deq_iters: int = 8
    deq_tol: float = 1.0e-4
    deq_beta: float = 0.7
    deq_f_solver: str = "fixed_point_iter"
    deq_b_solver: str = "fixed_point_iter"
    mlp_mult: int = 4
    u_l2_weight: float = 0.03
    proposal_kernel_size: int = 3
    refine_kernel_size: int = 3
    refine_lambda_init: float = -1.0
    refine_scale_init: float = -3.0
    refine_scale_range: float = 0.25
    core_kv_scale_init: float = -1.5
    memory_scale: float = 0.08
    memory_decay_min: float = 0.10
    memory_decay_max: float = 0.95
    memory_read_gate_init: float = -1.0
    memory_write_scale_init: float = -3.0


@dataclass
class MemoryState:
    state: torch.Tensor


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


def causal_depthwise(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    kernel = conv.kernel_size[0]
    out = conv(F.pad(x.transpose(1, 2), (kernel - 1, 0))).transpose(1, 2)
    return out[:, : x.shape[1], :]


def rms_normalize(x: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt().to(dtype=x.dtype)
    return x / rms


def causal_retention_scan(decay: torch.Tensor, write: torch.Tensor, mass_write: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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


def reset_memory_state_rows(state: Optional[MemoryState], reset_mask: torch.Tensor) -> Optional[MemoryState]:
    if state is None or not bool(reset_mask.any()):
        return state
    out = state.state.clone()
    out[reset_mask] = 0
    return MemoryState(state=out)


class ProposalNetwork(nn.Module):
    def __init__(self, cfg: AideenConfig):
        super().__init__()
        d = cfg.d_model
        hidden = cfg.mlp_mult * d
        self.norm = RMSNorm(d)
        self.conv = nn.Conv1d(d, d, kernel_size=max(1, cfg.proposal_kernel_size), groups=d, bias=False)
        self.point = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.out_norm = RMSNorm(d)
        self.last_stats: dict[str, float] = {}
        self.collect_stats = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        local = causal_depthwise(self.conv, xn)
        point = self.point(F.gelu(local))
        h = xn + local + point
        raw = self.mlp(h)
        proposal = self.out_norm(h + raw)
        if self.collect_stats:
            self.last_stats = {
                "proposal_local_rms": tensor_rms_float(local),
                "proposal_point_rms": tensor_rms_float(point),
                "proposal_h_rms": tensor_rms_float(h),
                "proposal_raw_delta_rms": tensor_rms_float(raw),
                "proposal_rms": tensor_rms_float(proposal),
            }
        else:
            self.last_stats = {}
        return proposal


class ResidualCoordinateCore(nn.Module):
    def __init__(self, cfg: AideenConfig):
        super().__init__()
        d = cfg.d_model
        hidden = cfg.mlp_mult * d
        self.cfg = cfg
        self.norm_u = RMSNorm(d)
        self.norm_p = RMSNorm(d)
        self.norm_x = RMSNorm(d)
        self.norm_mem = RMSNorm(d)
        self.u_conv = nn.Conv1d(d, d, kernel_size=max(1, cfg.refine_kernel_size), groups=d, bias=False)
        self.u_proj = nn.Linear(d, d, bias=False)
        self.p_proj = nn.Linear(d, d, bias=False)
        self.x_proj = nn.Linear(d, d, bias=False)
        self.refine_mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.lambda_logit = nn.Parameter(torch.tensor(cfg.refine_lambda_init))
        self.scale_logit = nn.Parameter(torch.tensor(cfg.refine_scale_init))
        self.dynamic_channel_scale_proj = nn.Linear(d, d, bias=True)
        nn.init.zeros_(self.dynamic_channel_scale_proj.weight)
        nn.init.zeros_(self.dynamic_channel_scale_proj.bias)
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
        self.memory_key = nn.Linear(d, d, bias=False)
        self.memory_value = nn.Linear(d, d, bias=False)
        self.memory_decay_proj = nn.Linear(d, d, bias=False)
        self.memory_gate = nn.Linear(d, d, bias=True)
        self.memory_out = nn.Linear(d, d, bias=False)
        self.memory_write_scale_logit = nn.Parameter(torch.tensor(cfg.memory_write_scale_init))
        nn.init.zeros_(self.memory_decay_proj.weight)
        nn.init.zeros_(self.memory_gate.weight)
        nn.init.constant_(self.memory_gate.bias, float(cfg.memory_read_gate_init))
        self.deq_beta = cfg.deq_beta
        self.last_stats: dict[str, float] = {}
        self.last_context_stats: dict[str, float] = {}
        self.collect_stats = False

    @staticmethod
    def shift_right(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        if x.shape[1] > 1:
            out[:, 1:, :] = x[:, :-1, :]
        return out

    def core_kv_read_from(self, key_source: torch.Tensor, value_source: torch.Tensor) -> torch.Tensor:
        key_prev = self.shift_right(key_source)
        value_prev = self.shift_right(value_source)
        xk = key_source * self.core_time_mix_k + key_prev * (1.0 - self.core_time_mix_k)
        xv = value_source * self.core_time_mix_v + value_prev * (1.0 - self.core_time_mix_v)
        xr = key_source * self.core_time_mix_r + key_prev * (1.0 - self.core_time_mix_r)
        xa = key_source * self.core_time_mix_a + key_prev * (1.0 - self.core_time_mix_a)
        k = F.softplus(self.core_key(xk))
        v = self.core_value(xv)
        r = torch.sigmoid(self.core_receptance(xr))
        decay_logits = self.core_decay_logit.to(dtype=key_source.dtype).view(1, -1) + self.core_decay_proj(xa)
        decay = 0.10 + 0.85 * torch.sigmoid(decay_logits)
        read_state, read_mass = causal_retention_scan(decay, k * v, k)
        read = r * read_state / read_mass.abs().clamp_min(1.0e-6)
        return torch.sigmoid(self.core_kv_scale_logit) * self.core_out(read)

    def precompute_context(self, proposal: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        pn = self.norm_p(proposal)
        xn = self.norm_x(x)
        p_base = self.p_proj(pn)
        x_base = self.x_proj(xn)
        px_base = p_base + x_base
        context = self.core_kv_read_from(px_base, px_base)
        if self.collect_stats:
            self.last_context_stats = {
                "core_context_p_base_rms": tensor_rms_float(p_base),
                "core_context_x_base_rms": tensor_rms_float(x_base),
                "core_context_px_base_rms": tensor_rms_float(px_base),
                "core_context_rms": tensor_rms_float(context),
                "core_kv_scale": tensor_mean_float(torch.sigmoid(self.core_kv_scale_logit)),
            }
        else:
            self.last_context_stats = {}
        return context

    def memory_scan(
        self,
        u: torch.Tensor,
        proposal: torch.Tensor,
        precomputed_context: torch.Tensor,
        memory_boundary: Optional[MemoryState],
    ) -> Tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        if memory_boundary is None:
            state = torch.zeros_like(u[:, 0, :])
        else:
            expected = (u.shape[0], u.shape[2])
            if tuple(memory_boundary.state.shape) != expected:
                raise ValueError(f"memory state shape mismatch: expected {expected}, got {tuple(memory_boundary.state.shape)}")
            state = memory_boundary.state.to(device=u.device, dtype=u.dtype)
        source = rms_normalize(proposal + u) + rms_normalize(precomputed_context)
        key = F.softplus(self.memory_key(source))
        value = torch.tanh(self.memory_value(source))
        decay_raw = torch.sigmoid(self.memory_decay_proj(source))
        decay = self.cfg.memory_decay_min + (self.cfg.memory_decay_max - self.cfg.memory_decay_min) * decay_raw
        gate = torch.sigmoid(self.memory_gate(source))
        write_scale = torch.sigmoid(self.memory_write_scale_logit).to(dtype=u.dtype, device=u.device)
        reads = []
        states = []
        for t in range(u.shape[1]):
            state = decay[:, t, :] * state + write_scale * key[:, t, :] * value[:, t, :]
            states.append(state)
            reads.append(gate[:, t, :] * self.memory_out(self.norm_mem(state)))
        memory_seq = torch.stack(states, dim=1)
        read_seq = float(self.cfg.memory_scale) * torch.stack(reads, dim=1)
        if self.collect_stats:
            read_raw = torch.stack(reads, dim=1)
            stats = {
                "memory_boundary_rms": tensor_rms_float(torch.zeros_like(u[:, 0, :]) if memory_boundary is None else memory_boundary.state),
                "memory_seq_rms": tensor_rms_float(memory_seq),
                "memory_read_rms": tensor_rms_float(read_seq),
                "memory_read_raw_rms": tensor_rms_float(read_raw),
                "memory_token_delta_rms": tensor_rms_float(read_seq[:, 1:, :] - read_seq[:, :-1, :]) if read_seq.shape[1] > 1 else 0.0,
                "memory_key_rms": tensor_rms_float(key),
                "memory_value_rms": tensor_rms_float(value),
                "memory_gate_mean": tensor_mean_float(gate),
                "memory_gate_std": tensor_std_float(gate),
                "memory_decay_mean": tensor_mean_float(decay),
                "memory_decay_min": tensor_min_float(decay),
                "memory_decay_max": tensor_max_float(decay),
                "memory_write_scale": tensor_mean_float(write_scale),
            }
        else:
            stats = {}
        return read_seq, memory_seq, stats

    def forward(
        self,
        u: torch.Tensor,
        proposal: torch.Tensor,
        x: torch.Tensor,
        *,
        precomputed_context: torch.Tensor,
        memory_boundary: Optional[MemoryState],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        un = self.norm_u(u)
        pn = self.norm_p(proposal)
        xn = self.norm_x(x)
        memory_read, memory_seq, memory_stats = self.memory_scan(u, proposal, precomputed_context, memory_boundary)
        u_local = causal_depthwise(self.u_conv, un)
        u_branch = self.u_proj(un + u_local)
        p_branch = self.p_proj(pn)
        x_branch = self.x_proj(xn)
        core_kv = precomputed_context
        h = rms_normalize(u_branch) + rms_normalize(p_branch) + rms_normalize(x_branch) + rms_normalize(core_kv)
        raw = self.refine_mlp(h)
        raw_rms = raw.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-6).to(dtype=raw.dtype)
        direction = raw / raw_rms
        lam = torch.sigmoid(self.lambda_logit)
        base_scale = torch.sigmoid(self.scale_logit)
        channel_logits = self.dynamic_channel_scale_proj(h.mean(dim=1, keepdim=True))
        scale_factor = (1.0 - self.cfg.refine_scale_range) + (2.0 * self.cfg.refine_scale_range * torch.sigmoid(channel_logits))
        scale_factor = scale_factor.to(dtype=raw.dtype).expand_as(raw)
        scale = base_scale * scale_factor
        candidate_u = lam * u + scale * direction + memory_read
        u_next = (1.0 - self.deq_beta) * u + self.deq_beta * candidate_u
        if self.collect_stats:
            self.last_stats = {
                "u_rms": tensor_rms_float(u),
                "u_local_rms": tensor_rms_float(u_local),
                "h_u_branch_rms": tensor_rms_float(u_branch),
                "h_p_branch_rms": tensor_rms_float(p_branch),
                "h_x_branch_rms": tensor_rms_float(x_branch),
                "h_combined_rms": tensor_rms_float(h),
                "h_u_p_cosine": tensor_cosine_mean_float(u_branch, p_branch),
                "h_u_x_cosine": tensor_cosine_mean_float(u_branch, x_branch),
                "h_u_c_cosine": tensor_cosine_mean_float(u_branch, core_kv),
                "h_p_x_cosine": tensor_cosine_mean_float(p_branch, x_branch),
                "core_kv_rms": tensor_rms_float(core_kv),
                "refine_raw_rms": tensor_rms_float(raw),
                "refine_lambda": tensor_mean_float(lam),
                "refine_base_scale": tensor_mean_float(base_scale),
                "refine_scale": tensor_mean_float(scale),
                "refine_scale_factor_mean": tensor_mean_float(scale_factor),
                "refine_scale_factor_std": tensor_std_float(scale_factor),
                "refine_scale_factor_min": tensor_min_float(scale_factor),
                "refine_scale_factor_max": tensor_max_float(scale_factor),
                "candidate_u_rms": tensor_rms_float(candidate_u),
                "u_step_rms": tensor_rms_float(u_next - u),
            }
            self.last_stats.update(self.last_context_stats)
            self.last_stats.update(memory_stats)
        else:
            self.last_stats = {}
        return u_next, memory_seq


class AideenModel(nn.Module):
    def __init__(self, cfg: AideenConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.proposal = ProposalNetwork(cfg)
        self.core = ResidualCoordinateCore(cfg)
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        if get_deq is None:
            raise RuntimeError("torchdeq is required. Install it in the active venv.")
        self.deq = get_deq(
            f_solver=cfg.deq_f_solver,
            b_solver=cfg.deq_b_solver,
            f_max_iter=cfg.deq_iters,
            b_max_iter=cfg.deq_iters,
            f_tol=cfg.deq_tol,
        )

    def forward(
        self,
        tokens_b: torch.Tensor,
        *,
        u_prev: Optional[torch.Tensor] = None,
        memory_state: Optional[MemoryState] = None,
        return_memory_state: bool = False,
        collect_stats: bool = False,
    ):
        x = self.embedding(tokens_b)
        self.proposal.collect_stats = collect_stats
        proposal = self.proposal(x)
        proposal_logits = self.lm_head(self.final_norm(proposal))
        u0 = torch.zeros_like(proposal) if u_prev is None else u_prev.detach()
        m0 = torch.zeros_like(proposal)
        z0 = torch.cat([u0, m0], dim=-1)
        self.core.collect_stats = collect_stats
        context = self.core.precompute_context(proposal, x)
        self.core.collect_stats = False

        def fixed_point_fn(joint: torch.Tensor) -> torch.Tensor:
            u, _memory_seq = joint.chunk(2, dim=-1)
            u_next, memory_seq_next = self.core(
                u,
                proposal,
                x,
                precomputed_context=context,
                memory_boundary=memory_state,
            )
            return torch.cat([u_next, memory_seq_next], dim=-1)

        joint_out, info = self.deq(
            fixed_point_fn,
            z0,
            solver_kwargs={"f_max_iter": self.cfg.deq_iters, "f_tol": self.cfg.deq_tol},
        )
        joint_star = joint_out[-1] if isinstance(joint_out, (list, tuple)) else joint_out
        u_star, memory_seq_star = joint_star.chunk(2, dim=-1)
        z_star = proposal + u_star
        logits = self.lm_head(self.final_norm(z_star))
        memory_state_out = MemoryState(state=memory_seq_star[:, -1, :]) if return_memory_state else None
        stats: dict[str, float] = {}
        if collect_stats:
            self.core.collect_stats = True
            with torch.no_grad():
                next_joint = fixed_point_fn(joint_star.detach())
            self.core.collect_stats = False
            stats = {
                "deq_abs_lowest": float(torch.as_tensor(info.get("abs_lowest", torch.tensor(float("nan")))).detach().float().mean().cpu()),
                "deq_rel_lowest": float(torch.as_tensor(info.get("rel_lowest", torch.tensor(float("nan")))).detach().float().mean().cpu()),
                "deq_nstep": float(torch.as_tensor(info.get("nstep", torch.tensor(float("nan")))).detach().float().mean().cpu()),
                "deq_residual_rms": tensor_rms_float(next_joint - joint_star),
                "deq_u_residual_rms": tensor_rms_float(next_joint[..., : self.cfg.d_model] - u_star),
                "deq_memory_residual_rms": tensor_rms_float(next_joint[..., self.cfg.d_model :] - memory_seq_star),
                "proposal_rms": tensor_rms_float(proposal),
                "u_star_rms": tensor_rms_float(u_star),
                "memory_star_rms": tensor_rms_float(memory_seq_star),
                "memory_state_out_rms": tensor_rms_float(memory_seq_star[:, -1, :]),
                "z_star_rms": tensor_rms_float(z_star),
                "u_to_proposal_ratio": tensor_rms_float(u_star) / max(tensor_rms_float(proposal), 1.0e-8),
                "z_star_proposal_cosine": tensor_cosine_mean_float(z_star, proposal),
            }
            stats.update(self.proposal.last_stats)
            stats.update(self.core.last_stats)
        return logits, proposal_logits, z_star, u_star, memory_state_out, stats


def detach_state(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if x is None else x.detach()


def detach_memory_state(state: Optional[MemoryState]) -> Optional[MemoryState]:
    return None if state is None else MemoryState(state=state.state.detach())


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
def evaluate_random(model: AideenModel, tokens: torch.Tensor, *, batch_size: int, seq_len: int, steps: int, device: torch.device) -> dict:
    model.eval()
    total = 0.0
    proposal_total = 0.0
    count = 0
    metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    proposal_metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    for _ in range(max(1, steps)):
        x, y = make_random_batch(tokens, batch_size, seq_len, device)
        logits, proposal_logits, _, _, _, _ = model(x)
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
    out = {"loss": avg, "ppl": math.exp(min(avg, 20.0)), "proposal_loss": proposal_avg, "deq_gain": proposal_avg - avg}
    out.update({key: value / max(1, count) for key, value in metric_sum.items()})
    out.update({f"proposal_{key}": value / max(1, count) for key, value in proposal_metric_sum.items()})
    model.train()
    return out


@torch.no_grad()
def evaluate_contiguous(model: AideenModel, tokens: torch.Tensor, *, batch_size: int, seq_len: int, steps: int, device: torch.device, seed: int) -> dict:
    model.eval()
    batcher = ContiguousStreamBatcher(tokens, batch_size, seq_len, device, seed=seed)
    u_state = None
    memory_state = None
    total = 0.0
    proposal_total = 0.0
    count = 0
    metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    proposal_metric_sum = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "target_prob": 0.0}
    for _ in range(max(1, steps)):
        x, y, reset = batcher.next()
        u_state = reset_rows(u_state, reset)
        memory_state = reset_memory_state_rows(memory_state, reset)
        logits, proposal_logits, _, u_star, memory_state_out, _ = model(
            x,
            u_prev=u_state,
            memory_state=memory_state,
            return_memory_state=True,
        )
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
        memory_state = detach_memory_state(memory_state_out)
    avg = total / max(1, count)
    proposal_avg = proposal_total / max(1, count)
    out = {"loss": avg, "ppl": math.exp(min(avg, 20.0)), "proposal_loss": proposal_avg, "deq_gain": proposal_avg - avg}
    out.update({key: value / max(1, count) for key, value in metric_sum.items()})
    out.update({f"proposal_{key}": value / max(1, count) for key, value in proposal_metric_sum.items()})
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="AIDEEN default residual-coordinate DEQ trainer")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--deq-beta", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=64)
    parser.add_argument("--eval-stateful", action="store_true")
    parser.add_argument(
        "--u-l2-weight",
        type=float,
        default=0.03,
        help="Validated FPM default: softly penalize correction energy so u remains a correction, not the whole model.",
    )
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--memory-scale", type=float, default=0.08)
    parser.add_argument("--memory-decay-min", type=float, default=0.10)
    parser.add_argument("--memory-decay-max", type=float, default=0.95)
    parser.add_argument("--memory-read-gate-init", type=float, default=-1.0)
    parser.add_argument("--memory-write-scale-init", type=float, default=-3.0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    all_tokens = load_byte_tokens(args.corpus)
    train_tokens, val_tokens = split_train_val(all_tokens, args.val_frac)
    cfg = AideenConfig(
        d_model=args.d_model,
        deq_beta=args.deq_beta,
        u_l2_weight=args.u_l2_weight,
        memory_scale=args.memory_scale,
        memory_decay_min=args.memory_decay_min,
        memory_decay_max=args.memory_decay_max,
        memory_read_gate_init=args.memory_read_gate_init,
        memory_write_scale_init=args.memory_write_scale_init,
    )
    model = AideenModel(cfg).to(device)
    with torch.no_grad():
        model(torch.zeros(1, 1, dtype=torch.long, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    params_total, params_trainable = parameter_counts(model)
    batcher = ContiguousStreamBatcher(train_tokens, args.batch_size, args.seq_len, device, seed=args.seed)

    print(
        "aideen_memory_deq_train "
        f"corpus={args.corpus} tokens={all_tokens.numel()} train_tokens={train_tokens.numel()} val_tokens={val_tokens.numel()} "
        f"device={device} params_total={params_total} params_trainable={params_trainable} "
        f"batch={args.batch_size} seq_len={args.seq_len} d_model={cfg.d_model} "
        f"deq_iters={cfg.deq_iters} deq_beta={cfg.deq_beta} deq_tol={cfg.deq_tol} "
        f"deq_f_solver={cfg.deq_f_solver} deq_b_solver={cfg.deq_b_solver} "
        f"proposal=local_conv core=fixed_causal_kv_context core_h_combine=branch_norm "
        f"refine=scale_channel refine_scale_range={cfg.refine_scale_range} "
        f"u_l2_weight={cfg.u_l2_weight} "
        f"memory=joint_deq_state memory_scale={cfg.memory_scale} "
        f"memory_decay_min={cfg.memory_decay_min} memory_decay_max={cfg.memory_decay_max} "
        f"memory_read_gate_init={cfg.memory_read_gate_init} memory_write_scale_init={cfg.memory_write_scale_init} "
        "architecture=fpm_joint_memory output_path=z_star_to_lm_head experimental_flags=none"
    )
    print(ARCHITECTURE_CONTRACT)

    running = torch.zeros((), device=device)
    running_count = 0
    last_log_time = time.perf_counter()
    u_state = None
    memory_state = None
    best_val = None

    for step in range(1, args.steps + 1):
        collect_stats = step == 1 or step % args.log_every == 0
        x, y, reset = batcher.next()
        u_state = reset_rows(u_state, reset)
        memory_state = reset_memory_state_rows(memory_state, reset)
        logits, proposal_logits, z_star, u_star, memory_state_out, stats = model(
            x,
            u_prev=u_state,
            memory_state=memory_state,
            return_memory_state=True,
            collect_stats=collect_stats,
        )
        main_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        proposal_loss = F.cross_entropy(proposal_logits.reshape(-1, proposal_logits.shape[-1]), y.reshape(-1))
        deq_train_gain = float((proposal_loss.detach() - main_loss.detach()).cpu())
        u_l2_loss = u_star.float().pow(2).mean()
        loss = main_loss + cfg.u_l2_weight * u_l2_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        u_state = detach_state(u_star)
        memory_state = detach_memory_state(memory_state_out)
        running = running + main_loss.detach()
        running_count += 1

        if collect_stats:
            elapsed = max(time.perf_counter() - last_log_time, 1.0e-6)
            tok_per_sec = running_count * args.batch_size * args.seq_len / elapsed
            avg_window_loss = float((running / max(1, running_count)).detach().cpu())
            metrics = prediction_metrics(logits.detach(), y)
            print(
                f"step={step} loss={float(main_loss.detach().cpu()):.4f} ppl_proxy={math.exp(min(float(main_loss.detach().cpu()), 20.0)):.2f} "
                f"avg_window_loss={avg_window_loss:.4f} proposal_loss={float(proposal_loss.detach().cpu()):.4f} "
                f"deq_train_gain={deq_train_gain:.6f} u_l2_loss={float(u_l2_loss.detach().cpu()):.6f} "
                f"total_loss={float(loss.detach().cpu()):.4f} grad_norm={float(torch.as_tensor(grad_norm).detach().cpu()):.4f} "
                f"deq_abs={stats.get('deq_abs_lowest', float('nan')):.6f} deq_rel={stats.get('deq_rel_lowest', float('nan')):.6f} "
                f"deq_nstep={stats.get('deq_nstep', float('nan')):.1f} deq_residual={stats.get('deq_residual_rms', float('nan')):.6f} "
                f"deq_u_residual={stats.get('deq_u_residual_rms', float('nan')):.6f} "
                f"deq_memory_residual={stats.get('deq_memory_residual_rms', float('nan')):.6f} "
                f"proposal_rms={stats.get('proposal_rms', 0.0):.6f} u_star_rms={stats.get('u_star_rms', 0.0):.6f} "
                f"memory_star_rms={stats.get('memory_star_rms', 0.0):.6f} memory_state_out_rms={stats.get('memory_state_out_rms', 0.0):.6f} "
                f"z_star_rms={stats.get('z_star_rms', 0.0):.6f} u_to_proposal_ratio={stats.get('u_to_proposal_ratio', 0.0):.6f} "
                f"z_star_proposal_cosine={stats.get('z_star_proposal_cosine', 0.0):.6f} "
                f"proposal_local_rms={stats.get('proposal_local_rms', 0.0):.6f} proposal_point_rms={stats.get('proposal_point_rms', 0.0):.6f} "
                f"proposal_h_rms={stats.get('proposal_h_rms', 0.0):.6f} proposal_raw_delta_rms={stats.get('proposal_raw_delta_rms', 0.0):.6f} "
                f"u_local_rms={stats.get('u_local_rms', 0.0):.6f} h_u_branch_rms={stats.get('h_u_branch_rms', 0.0):.6f} "
                f"h_p_branch_rms={stats.get('h_p_branch_rms', 0.0):.6f} h_x_branch_rms={stats.get('h_x_branch_rms', 0.0):.6f} "
                f"h_combined_rms={stats.get('h_combined_rms', 0.0):.6f} h_u_p_cosine={stats.get('h_u_p_cosine', 0.0):.6f} "
                f"h_u_x_cosine={stats.get('h_u_x_cosine', 0.0):.6f} h_u_c_cosine={stats.get('h_u_c_cosine', 0.0):.6f} "
                f"h_p_x_cosine={stats.get('h_p_x_cosine', 0.0):.6f} core_kv_rms={stats.get('core_kv_rms', 0.0):.6f} "
                f"core_kv_scale={stats.get('core_kv_scale', 0.0):.6f} core_context_rms={stats.get('core_context_rms', 0.0):.6f} "
                f"refine_raw_rms={stats.get('refine_raw_rms', 0.0):.6f} refine_lambda={stats.get('refine_lambda', 0.0):.6f} "
                f"refine_base_scale={stats.get('refine_base_scale', 0.0):.6f} refine_scale={stats.get('refine_scale', 0.0):.6f} "
                f"refine_scale_factor_mean={stats.get('refine_scale_factor_mean', 0.0):.6f} "
                f"refine_scale_factor_std={stats.get('refine_scale_factor_std', 0.0):.6f} "
                f"refine_scale_factor_min={stats.get('refine_scale_factor_min', 0.0):.6f} "
                f"refine_scale_factor_max={stats.get('refine_scale_factor_max', 0.0):.6f} "
                f"candidate_u_rms={stats.get('candidate_u_rms', 0.0):.6f} u_step_rms={stats.get('u_step_rms', 0.0):.6f} "
                f"memory_boundary_rms={stats.get('memory_boundary_rms', 0.0):.6f} "
                f"memory_seq_rms={stats.get('memory_seq_rms', 0.0):.6f} "
                f"memory_read_rms={stats.get('memory_read_rms', 0.0):.6f} "
                f"memory_read_raw_rms={stats.get('memory_read_raw_rms', 0.0):.6f} "
                f"memory_token_delta_rms={stats.get('memory_token_delta_rms', 0.0):.6f} "
                f"memory_key_rms={stats.get('memory_key_rms', 0.0):.6f} "
                f"memory_value_rms={stats.get('memory_value_rms', 0.0):.6f} "
                f"memory_gate_mean={stats.get('memory_gate_mean', 0.0):.6f} "
                f"memory_gate_std={stats.get('memory_gate_std', 0.0):.6f} "
                f"memory_decay_mean={stats.get('memory_decay_mean', 0.0):.6f} "
                f"memory_decay_min={stats.get('memory_decay_min', 0.0):.6f} "
                f"memory_decay_max={stats.get('memory_decay_max', 0.0):.6f} "
                f"memory_write_scale={stats.get('memory_write_scale', 0.0):.6f} "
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

    if best_val is not None:
        print(f"summary best_eval_loss={best_val:.4f}")


if __name__ == "__main__":
    main()
