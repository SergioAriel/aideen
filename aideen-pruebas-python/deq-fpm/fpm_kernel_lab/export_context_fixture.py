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
    parser = argparse.ArgumentParser(description="Export deterministic FPM context-precompute fixture from Python reference.")
    parser.add_argument("--model-file", type=Path, default=Path("../aideen-memory-deq.py"))
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_context"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    module = load_model_module(args.model_file.resolve())
    device = module.choose_device(args.device)
    torch.manual_seed(args.seed)
    cfg = module.AideenConfig(d_model=args.d_model)
    core = module.ResidualCoordinateCore(cfg).to(device).eval()
    b, t, d = args.batch_size, args.seq_len, args.d_model
    proposal = torch.randn(b, t, d, device=device)
    x = torch.randn(b, t, d, device=device) * 0.8
    with torch.no_grad():
        context = core.precompute_context(proposal, x)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "meta": {"target": "fpm_context", "seed": args.seed, "batch_size": b, "seq_len": t, "d_model": d},
        "inputs": {
            "proposal": write_f32(out_dir / "input_proposal.f32", proposal),
            "x": write_f32(out_dir / "input_x.f32", x),
        },
        "weights": {
            "norm_p_weight": write_f32(out_dir / "weight_norm_p.f32", core.norm_p.weight),
            "norm_x_weight": write_f32(out_dir / "weight_norm_x.f32", core.norm_x.weight),
            "p_proj_weight": write_f32(out_dir / "weight_p_proj.f32", core.p_proj.weight),
            "x_proj_weight": write_f32(out_dir / "weight_x_proj.f32", core.x_proj.weight),
            "core_time_mix_k": write_f32(out_dir / "weight_core_time_mix_k.f32", core.core_time_mix_k.reshape(d)),
            "core_time_mix_v": write_f32(out_dir / "weight_core_time_mix_v.f32", core.core_time_mix_v.reshape(d)),
            "core_time_mix_r": write_f32(out_dir / "weight_core_time_mix_r.f32", core.core_time_mix_r.reshape(d)),
            "core_time_mix_a": write_f32(out_dir / "weight_core_time_mix_a.f32", core.core_time_mix_a.reshape(d)),
            "core_key_weight": write_f32(out_dir / "weight_core_key.f32", core.core_key.weight),
            "core_value_weight": write_f32(out_dir / "weight_core_value.f32", core.core_value.weight),
            "core_receptance_weight": write_f32(out_dir / "weight_core_receptance.f32", core.core_receptance.weight),
            "core_decay_weight": write_f32(out_dir / "weight_core_decay.f32", core.core_decay_proj.weight),
            "core_decay_logit": write_f32(out_dir / "bias_core_decay_logit.f32", core.core_decay_logit),
            "core_out_weight": write_f32(out_dir / "weight_core_out.f32", core.core_out.weight),
            "core_kv_scale_logit": write_f32(out_dir / "scalar_core_kv_scale_logit.f32", core.core_kv_scale_logit.reshape(1)),
        },
        "reference": {
            "context": write_f32(out_dir / "ref_context.f32", context),
        },
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(
        "exported_fpm_context_fixture "
        f"dir={out_dir} batch={b} seq_len={t} d_model={d} "
        f"context_rms={float(context.float().pow(2).mean().sqrt().cpu()):.8f}"
    )


if __name__ == "__main__":
    main()
