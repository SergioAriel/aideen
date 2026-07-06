from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F


def load_aideen_memory_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("aideen_memory_deq", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def causal_depthwise(conv: torch.nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    kernel = conv.kernel_size[0]
    out = conv(F.pad(x.transpose(1, 2), (kernel - 1, 0))).transpose(1, 2)
    return out[:, : x.shape[1], :]


def memory_scan_functional(
    module: Any,
    core: torch.nn.Module,
    cfg: Any,
    u: torch.Tensor,
    proposal: torch.Tensor,
    precomputed_context: torch.Tensor,
    memory_boundary: Optional[Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if memory_boundary is None:
        state = torch.zeros_like(u[:, 0, :])
    else:
        expected = (u.shape[0], u.shape[2])
        if tuple(memory_boundary.state.shape) != expected:
            raise ValueError(f"memory state shape mismatch: expected {expected}, got {tuple(memory_boundary.state.shape)}")
        state = memory_boundary.state.to(device=u.device, dtype=u.dtype)

    source = module.rms_normalize(proposal + u) + module.rms_normalize(precomputed_context)
    key = F.softplus(core.memory_key(source))
    value = torch.tanh(core.memory_value(source))
    decay_raw = torch.sigmoid(core.memory_decay_proj(source))
    decay = cfg.memory_decay_min + (cfg.memory_decay_max - cfg.memory_decay_min) * decay_raw
    gate = torch.sigmoid(core.memory_gate(source))
    write_scale = torch.sigmoid(core.memory_write_scale_logit).to(dtype=u.dtype, device=u.device)

    reads = []
    states = []
    for t in range(u.shape[1]):
        state = decay[:, t, :] * state + write_scale * key[:, t, :] * value[:, t, :]
        states.append(state)
        reads.append(gate[:, t, :] * core.memory_out(core.norm_mem(state)))
    return float(cfg.memory_scale) * torch.stack(reads, dim=1), torch.stack(states, dim=1)


def core_iteration_functional(
    module: Any,
    core: torch.nn.Module,
    cfg: Any,
    u: torch.Tensor,
    proposal: torch.Tensor,
    x: torch.Tensor,
    precomputed_context: torch.Tensor,
    memory_boundary: Optional[Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    un = core.norm_u(u)
    pn = core.norm_p(proposal)
    xn = core.norm_x(x)
    memory_read, memory_seq = memory_scan_functional(module, core, cfg, u, proposal, precomputed_context, memory_boundary)
    u_local = causal_depthwise(core.u_conv, un)
    u_branch = core.u_proj(un + u_local)
    p_branch = core.p_proj(pn)
    x_branch = core.x_proj(xn)
    h = module.rms_normalize(u_branch) + module.rms_normalize(p_branch) + module.rms_normalize(x_branch) + module.rms_normalize(precomputed_context)
    raw = core.refine_mlp(h)
    raw_rms = raw.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-6).to(dtype=raw.dtype)
    direction = raw / raw_rms
    lam = torch.sigmoid(core.lambda_logit)
    base_scale = torch.sigmoid(core.scale_logit)
    channel_logits = core.dynamic_channel_scale_proj(h.mean(dim=1, keepdim=True))
    scale_factor = (1.0 - cfg.refine_scale_range) + (2.0 * cfg.refine_scale_range * torch.sigmoid(channel_logits))
    scale_factor = scale_factor.to(dtype=raw.dtype).expand_as(raw)
    candidate_u = lam * u + (base_scale * scale_factor) * direction + memory_read
    u_next = (1.0 - cfg.deq_beta) * u + cfg.deq_beta * candidate_u
    return u_next, memory_seq


def max_abs(x: torch.Tensor) -> float:
    return float(x.detach().float().abs().max().cpu())


def rms(x: torch.Tensor) -> float:
    return float(x.detach().float().pow(2).mean().sqrt().cpu())


def time_call(fn, *, warmup: int, iters: int, device: torch.device) -> list[float]:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        sync(device)
        times = []
        for _ in range(iters):
            sync(device)
            start = time.perf_counter()
            fn()
            sync(device)
            times.append(time.perf_counter() - start)
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark and equivalence-test one AIDEEN FPM core iteration.")
    parser.add_argument("--model-file", type=Path, default=Path("aideen-memory-deq.py"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--atol", type=float, default=1.0e-6)
    parser.add_argument("--rtol", type=float, default=1.0e-5)
    args = parser.parse_args()

    module = load_aideen_memory_module(args.model_file.resolve())
    device = module.choose_device(args.device)
    torch.manual_seed(args.seed)

    cfg = module.AideenConfig(d_model=args.d_model)
    core = module.ResidualCoordinateCore(cfg).to(device).eval()
    b, t, d = args.batch_size, args.seq_len, args.d_model

    u = torch.randn(b, t, d, device=device) * 0.15
    proposal = torch.randn(b, t, d, device=device)
    x = torch.randn(b, t, d, device=device)
    context = torch.randn(b, t, d, device=device) * 0.05
    boundary = module.MemoryState(state=torch.randn(b, d, device=device) * 0.1)

    with torch.no_grad():
        ref_u, ref_seq = core(u, proposal, x, precomputed_context=context, memory_boundary=boundary)
        fn_u, fn_seq = core_iteration_functional(module, core, cfg, u, proposal, x, context, boundary)

    u_diff = ref_u - fn_u
    seq_diff = ref_seq - fn_seq
    u_ok = torch.allclose(ref_u, fn_u, atol=args.atol, rtol=args.rtol)
    seq_ok = torch.allclose(ref_seq, fn_seq, atol=args.atol, rtol=args.rtol)

    ref_times = time_call(lambda: core(u, proposal, x, precomputed_context=context, memory_boundary=boundary), warmup=args.warmup, iters=args.iters, device=device)
    fn_times = time_call(
        lambda: core_iteration_functional(module, core, cfg, u, proposal, x, context, boundary),
        warmup=args.warmup,
        iters=args.iters,
        device=device,
    )

    print(
        "fpm_core_iteration_bench "
        f"device={device} batch={b} seq_len={t} d_model={d} warmup={args.warmup} iters={args.iters} "
        f"u_ok={int(u_ok)} seq_ok={int(seq_ok)} "
        f"u_max_abs={max_abs(u_diff):.8g} u_rms={rms(u_diff):.8g} "
        f"seq_max_abs={max_abs(seq_diff):.8g} seq_rms={rms(seq_diff):.8g} "
        f"reference_ms_mean={statistics.mean(ref_times) * 1000.0:.3f} "
        f"reference_ms_p50={statistics.median(ref_times) * 1000.0:.3f} "
        f"functional_ms_mean={statistics.mean(fn_times) * 1000.0:.3f} "
        f"functional_ms_p50={statistics.median(fn_times) * 1000.0:.3f}"
    )
    if not (u_ok and seq_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
