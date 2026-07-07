from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_model_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("aideen_memory_deq_reference", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_f32(path: Path, tensor: torch.Tensor) -> dict[str, object]:
    arr = tensor.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)
    return {"file": path.name, "shape": list(arr.shape), "dtype": "f32"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export deterministic FPM memory-scan fixture from the Python reference.")
    parser.add_argument("--model-file", type=Path, default=Path("../aideen-memory-deq.py"))
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_memory_scan"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundary-mode", choices=("random", "zero"), default="random")
    args = parser.parse_args()

    module = load_model_module(args.model_file.resolve())
    device = module.choose_device(args.device)
    torch.manual_seed(args.seed)

    cfg = module.AideenConfig(d_model=args.d_model)
    core = module.ResidualCoordinateCore(cfg).to(device).eval()
    b, t, d = args.batch_size, args.seq_len, args.d_model

    u = torch.randn(b, t, d, device=device) * 0.15
    proposal = torch.randn(b, t, d, device=device)
    context = torch.randn(b, t, d, device=device) * 0.05
    if args.boundary_mode == "random":
        memory_boundary = torch.randn(b, d, device=device) * 0.1
    else:
        memory_boundary = torch.zeros(b, d, device=device)
    boundary = module.MemoryState(state=memory_boundary)

    with torch.no_grad():
        read_seq, memory_seq, _ = core.memory_scan(u, proposal, context, boundary)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "meta": {
            "seed": args.seed,
            "batch_size": b,
            "seq_len": t,
            "d_model": d,
            "memory_scale": cfg.memory_scale,
            "memory_decay_min": cfg.memory_decay_min,
            "memory_decay_max": cfg.memory_decay_max,
            "boundary_mode": args.boundary_mode,
        },
        "inputs": {},
        "weights": {},
        "reference": {},
    }

    manifest["inputs"] = {
        "u": write_f32(out_dir / "input_u.f32", u),
        "proposal": write_f32(out_dir / "input_proposal.f32", proposal),
        "context": write_f32(out_dir / "input_context.f32", context),
        "memory_boundary": write_f32(out_dir / "input_memory_boundary.f32", memory_boundary),
    }
    manifest["weights"] = {
        "memory_key_weight": write_f32(out_dir / "weight_memory_key.f32", core.memory_key.weight),
        "memory_value_weight": write_f32(out_dir / "weight_memory_value.f32", core.memory_value.weight),
        "memory_decay_weight": write_f32(out_dir / "weight_memory_decay.f32", core.memory_decay_proj.weight),
        "memory_gate_weight": write_f32(out_dir / "weight_memory_gate.f32", core.memory_gate.weight),
        "memory_gate_bias": write_f32(out_dir / "bias_memory_gate.f32", core.memory_gate.bias),
        "memory_out_weight": write_f32(out_dir / "weight_memory_out.f32", core.memory_out.weight),
        "norm_mem_weight": write_f32(out_dir / "weight_norm_mem.f32", core.norm_mem.weight),
        "memory_write_scale_logit": write_f32(out_dir / "scalar_memory_write_scale_logit.f32", core.memory_write_scale_logit.reshape(1)),
    }
    manifest["reference"] = {
        "read_seq": write_f32(out_dir / "ref_read_seq.f32", read_seq),
        "memory_seq": write_f32(out_dir / "ref_memory_seq.f32", memory_seq),
        "memory_state_out": write_f32(out_dir / "ref_memory_state_out.f32", memory_seq[:, -1, :]),
    }

    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print(
        "exported_fpm_memory_scan_fixture "
        f"dir={out_dir} batch={b} seq_len={t} d_model={d} "
        f"boundary_mode={args.boundary_mode} "
        f"read_rms={float(read_seq.float().pow(2).mean().sqrt().cpu()):.8f} "
        f"memory_seq_rms={float(memory_seq.float().pow(2).mean().sqrt().cpu()):.8f}"
    )


if __name__ == "__main__":
    main()
