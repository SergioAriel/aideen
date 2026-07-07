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


def write_scalar(path: Path, value: float) -> dict[str, object]:
    arr = np.asarray([value], dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)
    return {"file": path.name, "shape": [1], "dtype": "f32"}


def grad_or_zero(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.grad is None:
        return torch.zeros_like(tensor)
    return tensor.grad


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch oracle for FPM core u_next-stage backward.")
    parser.add_argument("--model-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_core_unext_backward"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model_file = args.model_file or (Path(__file__).resolve().parent.parent / "aideen-memory-deq.py")
    module = load_model_module(model_file.resolve())
    device = module.choose_device(args.device)
    torch.manual_seed(args.seed)

    cfg = module.AideenConfig(d_model=args.d_model)
    core = module.ResidualCoordinateCore(cfg).to(device).train()
    b, t, d = args.batch_size, args.seq_len, args.d_model

    u = (torch.randn(b, t, d, device=device) * 0.15).requires_grad_(True)
    raw = (torch.randn(b, t, d, device=device) * 0.2).requires_grad_(True)
    h_mean = (torch.randn(b, d, device=device) * 0.1).requires_grad_(True)
    memory_read = (torch.randn(b, t, d, device=device) * 0.03).requires_grad_(True)
    grad_u_next = torch.randn(b, t, d, device=device) * 0.01

    channel_logits = core.dynamic_channel_scale_proj(h_mean).unsqueeze(1)
    scale_factor = (1.0 - cfg.refine_scale_range) + (2.0 * cfg.refine_scale_range * torch.sigmoid(channel_logits))
    lam = torch.sigmoid(core.lambda_logit)
    base_scale = torch.sigmoid(core.scale_logit)
    raw_rms = raw.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-6).to(dtype=raw.dtype)
    candidate = lam * u + (base_scale * scale_factor) * (raw / raw_rms) + memory_read
    u_next = (1.0 - cfg.deq_beta) * u + cfg.deq_beta * candidate
    objective = (u_next * grad_u_next).sum()
    objective.backward()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "meta": {
            "target": "fpm_core_unext_backward",
            "seed": args.seed,
            "batch_size": b,
            "seq_len": t,
            "d_model": d,
            "deq_beta": cfg.deq_beta,
            "refine_scale_range": cfg.refine_scale_range,
        },
        "inputs": {
            "u": write_f32(out_dir / "input_u.f32", u),
            "raw": write_f32(out_dir / "input_raw.f32", raw),
            "h_mean": write_f32(out_dir / "input_h_mean.f32", h_mean),
            "memory_read": write_f32(out_dir / "input_memory_read.f32", memory_read),
            "grad_u_next": write_f32(out_dir / "input_grad_u_next.f32", grad_u_next),
        },
        "weights": {
            "lambda_logit": write_f32(out_dir / "scalar_lambda_logit.f32", core.lambda_logit.reshape(1)),
            "scale_logit": write_f32(out_dir / "scalar_scale_logit.f32", core.scale_logit.reshape(1)),
            "dynamic_channel_scale_weight": write_f32(
                out_dir / "weight_dynamic_channel_scale.f32", core.dynamic_channel_scale_proj.weight
            ),
            "dynamic_channel_scale_bias": write_f32(
                out_dir / "bias_dynamic_channel_scale.f32", core.dynamic_channel_scale_proj.bias
            ),
            "deq_beta": write_scalar(out_dir / "scalar_deq_beta.f32", cfg.deq_beta),
            "refine_scale_range": write_scalar(out_dir / "scalar_refine_scale_range.f32", cfg.refine_scale_range),
        },
        "reference": {
            "u_next": write_f32(out_dir / "ref_u_next.f32", u_next),
            "grad_u": write_f32(out_dir / "ref_grad_u.f32", grad_or_zero(u)),
            "grad_raw": write_f32(out_dir / "ref_grad_raw.f32", grad_or_zero(raw)),
            "grad_h_mean": write_f32(out_dir / "ref_grad_h_mean.f32", grad_or_zero(h_mean)),
            "grad_memory_read": write_f32(out_dir / "ref_grad_memory_read.f32", grad_or_zero(memory_read)),
            "grad_lambda_logit": write_f32(out_dir / "ref_grad_lambda_logit.f32", grad_or_zero(core.lambda_logit).reshape(1)),
            "grad_scale_logit": write_f32(out_dir / "ref_grad_scale_logit.f32", grad_or_zero(core.scale_logit).reshape(1)),
            "grad_dynamic_channel_scale_weight": write_f32(
                out_dir / "ref_grad_dynamic_channel_scale_weight.f32",
                grad_or_zero(core.dynamic_channel_scale_proj.weight),
            ),
            "grad_dynamic_channel_scale_bias": write_f32(
                out_dir / "ref_grad_dynamic_channel_scale_bias.f32",
                grad_or_zero(core.dynamic_channel_scale_proj.bias),
            ),
        },
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print(
        "exported_fpm_core_unext_backward_fixture "
        f"dir={out_dir} batch={b} seq_len={t} d_model={d} "
        f"u_next_rms={float(u_next.float().pow(2).mean().sqrt().detach().cpu()):.8f} "
        f"grad_raw_rms={float(grad_or_zero(raw).float().pow(2).mean().sqrt().detach().cpu()):.8f}"
    )


if __name__ == "__main__":
    main()
