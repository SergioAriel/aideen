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


def choose_device(module: Any, requested: str) -> torch.device:
    return module.choose_device(requested)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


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
    memory_seq = torch.stack(states, dim=1)
    read_seq = float(cfg.memory_scale) * torch.stack(reads, dim=1)
    return read_seq, memory_seq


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
    parser = argparse.ArgumentParser(description="Benchmark and equivalence-test AIDEEN FPM memory_scan.")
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
    device = choose_device(module, args.device)
    torch.manual_seed(args.seed)

    cfg = module.AideenConfig(d_model=args.d_model)
    core = module.ResidualCoordinateCore(cfg).to(device).eval()
    b, t, d = args.batch_size, args.seq_len, args.d_model

    u = torch.randn(b, t, d, device=device) * 0.15
    proposal = torch.randn(b, t, d, device=device)
    context = torch.randn(b, t, d, device=device) * 0.05
    boundary = module.MemoryState(state=torch.randn(b, d, device=device) * 0.1)

    with torch.no_grad():
        ref_read, ref_seq, _ = core.memory_scan(u, proposal, context, boundary)
        fn_read, fn_seq = memory_scan_functional(module, core, cfg, u, proposal, context, boundary)

    read_diff = ref_read - fn_read
    seq_diff = ref_seq - fn_seq
    read_ok = torch.allclose(ref_read, fn_read, atol=args.atol, rtol=args.rtol)
    seq_ok = torch.allclose(ref_seq, fn_seq, atol=args.atol, rtol=args.rtol)

    ref_times = time_call(lambda: core.memory_scan(u, proposal, context, boundary), warmup=args.warmup, iters=args.iters, device=device)
    fn_times = time_call(
        lambda: memory_scan_functional(module, core, cfg, u, proposal, context, boundary),
        warmup=args.warmup,
        iters=args.iters,
        device=device,
    )

    print(
        "fpm_memory_scan_bench "
        f"device={device} batch={b} seq_len={t} d_model={d} warmup={args.warmup} iters={args.iters} "
        f"read_ok={int(read_ok)} seq_ok={int(seq_ok)} "
        f"read_max_abs={max_abs(read_diff):.8g} read_rms={rms(read_diff):.8g} "
        f"seq_max_abs={max_abs(seq_diff):.8g} seq_rms={rms(seq_diff):.8g} "
        f"reference_ms_mean={statistics.mean(ref_times) * 1000.0:.3f} "
        f"reference_ms_p50={statistics.median(ref_times) * 1000.0:.3f} "
        f"functional_ms_mean={statistics.mean(fn_times) * 1000.0:.3f} "
        f"functional_ms_p50={statistics.median(fn_times) * 1000.0:.3f}"
    )
    if not (read_ok and seq_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
