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
    parser = argparse.ArgumentParser(
        description="Export deterministic FPM core backward fixture from PyTorch autograd."
    )
    parser.add_argument("--model-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_core_backward"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundary-mode", choices=("random", "zero"), default="random")
    args = parser.parse_args()

    model_file = args.model_file or (Path(__file__).resolve().parent.parent / "aideen-memory-deq.py")
    module = load_model_module(model_file.resolve())
    device = module.choose_device(args.device)
    torch.manual_seed(args.seed)

    cfg = module.AideenConfig(d_model=args.d_model)
    core = module.ResidualCoordinateCore(cfg).to(device).train()
    core.zero_grad(set_to_none=True)
    b, t, d = args.batch_size, args.seq_len, args.d_model

    u = (torch.randn(b, t, d, device=device) * 0.15).requires_grad_(True)
    proposal = torch.randn(b, t, d, device=device, requires_grad=True)
    x = (torch.randn(b, t, d, device=device) * 0.8).requires_grad_(True)
    context = (torch.randn(b, t, d, device=device) * 0.05).requires_grad_(True)
    if args.boundary_mode == "random":
        memory_boundary = (torch.randn(b, d, device=device) * 0.1).requires_grad_(True)
    else:
        memory_boundary = torch.zeros(b, d, device=device, requires_grad=True)
    boundary = module.MemoryState(state=memory_boundary)
    grad_u_next = torch.randn(b, t, d, device=device) * 0.01

    u_next, memory_seq = core(u, proposal, x, precomputed_context=context, memory_boundary=boundary)
    objective = (u_next * grad_u_next).sum()
    objective.backward()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "meta": {
            "target": "fpm_core_backward",
            "seed": args.seed,
            "batch_size": b,
            "seq_len": t,
            "d_model": d,
            "mlp_mult": cfg.mlp_mult,
            "refine_kernel_size": cfg.refine_kernel_size,
            "deq_beta": cfg.deq_beta,
            "refine_scale_range": cfg.refine_scale_range,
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
        "x": write_f32(out_dir / "input_x.f32", x),
        "context": write_f32(out_dir / "input_context.f32", context),
        "memory_boundary": write_f32(out_dir / "input_memory_boundary.f32", memory_boundary),
        "grad_u_next": write_f32(out_dir / "input_grad_u_next.f32", grad_u_next),
    }
    manifest["weights"] = {
        "norm_u_weight": write_f32(out_dir / "weight_norm_u.f32", core.norm_u.weight),
        "norm_p_weight": write_f32(out_dir / "weight_norm_p.f32", core.norm_p.weight),
        "norm_x_weight": write_f32(out_dir / "weight_norm_x.f32", core.norm_x.weight),
        "norm_mem_weight": write_f32(out_dir / "weight_norm_mem.f32", core.norm_mem.weight),
        "u_conv_weight": write_f32(out_dir / "weight_u_conv.f32", core.u_conv.weight),
        "u_proj_weight": write_f32(out_dir / "weight_u_proj.f32", core.u_proj.weight),
        "p_proj_weight": write_f32(out_dir / "weight_p_proj.f32", core.p_proj.weight),
        "x_proj_weight": write_f32(out_dir / "weight_x_proj.f32", core.x_proj.weight),
        "refine_mlp_0_weight": write_f32(out_dir / "weight_refine_mlp_0.f32", core.refine_mlp[0].weight),
        "refine_mlp_0_bias": write_f32(out_dir / "bias_refine_mlp_0.f32", core.refine_mlp[0].bias),
        "refine_mlp_2_weight": write_f32(out_dir / "weight_refine_mlp_2.f32", core.refine_mlp[2].weight),
        "refine_mlp_2_bias": write_f32(out_dir / "bias_refine_mlp_2.f32", core.refine_mlp[2].bias),
        "lambda_logit": write_f32(out_dir / "scalar_lambda_logit.f32", core.lambda_logit.reshape(1)),
        "scale_logit": write_f32(out_dir / "scalar_scale_logit.f32", core.scale_logit.reshape(1)),
        "dynamic_channel_scale_weight": write_f32(
            out_dir / "weight_dynamic_channel_scale.f32", core.dynamic_channel_scale_proj.weight
        ),
        "dynamic_channel_scale_bias": write_f32(
            out_dir / "bias_dynamic_channel_scale.f32", core.dynamic_channel_scale_proj.bias
        ),
        "memory_key_weight": write_f32(out_dir / "weight_memory_key.f32", core.memory_key.weight),
        "memory_value_weight": write_f32(out_dir / "weight_memory_value.f32", core.memory_value.weight),
        "memory_decay_weight": write_f32(out_dir / "weight_memory_decay.f32", core.memory_decay_proj.weight),
        "memory_gate_weight": write_f32(out_dir / "weight_memory_gate.f32", core.memory_gate.weight),
        "memory_gate_bias": write_f32(out_dir / "bias_memory_gate.f32", core.memory_gate.bias),
        "memory_out_weight": write_f32(out_dir / "weight_memory_out.f32", core.memory_out.weight),
        "memory_write_scale_logit": write_f32(
            out_dir / "scalar_memory_write_scale_logit.f32", core.memory_write_scale_logit.reshape(1)
        ),
        "deq_beta": write_scalar(out_dir / "scalar_deq_beta.f32", cfg.deq_beta),
        "refine_scale_range": write_scalar(out_dir / "scalar_refine_scale_range.f32", cfg.refine_scale_range),
    }
    manifest["reference"] = {
        "u_next": write_f32(out_dir / "ref_u_next.f32", u_next),
        "memory_seq": write_f32(out_dir / "ref_memory_seq.f32", memory_seq),
        "grad_u": write_f32(out_dir / "ref_grad_u.f32", grad_or_zero(u)),
        "grad_proposal": write_f32(out_dir / "ref_grad_proposal.f32", grad_or_zero(proposal)),
        "grad_x": write_f32(out_dir / "ref_grad_x.f32", grad_or_zero(x)),
        "grad_context": write_f32(out_dir / "ref_grad_context.f32", grad_or_zero(context)),
        "grad_memory_boundary": write_f32(out_dir / "ref_grad_memory_boundary.f32", grad_or_zero(memory_boundary)),
        "grad_norm_u_weight": write_f32(out_dir / "ref_grad_norm_u.f32", grad_or_zero(core.norm_u.weight)),
        "grad_norm_p_weight": write_f32(out_dir / "ref_grad_norm_p.f32", grad_or_zero(core.norm_p.weight)),
        "grad_norm_x_weight": write_f32(out_dir / "ref_grad_norm_x.f32", grad_or_zero(core.norm_x.weight)),
        "grad_norm_mem_weight": write_f32(out_dir / "ref_grad_norm_mem.f32", grad_or_zero(core.norm_mem.weight)),
        "grad_u_conv_weight": write_f32(out_dir / "ref_grad_u_conv.f32", grad_or_zero(core.u_conv.weight)),
        "grad_u_proj_weight": write_f32(out_dir / "ref_grad_u_proj.f32", grad_or_zero(core.u_proj.weight)),
        "grad_p_proj_weight": write_f32(out_dir / "ref_grad_p_proj.f32", grad_or_zero(core.p_proj.weight)),
        "grad_x_proj_weight": write_f32(out_dir / "ref_grad_x_proj.f32", grad_or_zero(core.x_proj.weight)),
        "grad_refine_mlp_0_weight": write_f32(
            out_dir / "ref_grad_refine_mlp_0_weight.f32", grad_or_zero(core.refine_mlp[0].weight)
        ),
        "grad_refine_mlp_0_bias": write_f32(
            out_dir / "ref_grad_refine_mlp_0_bias.f32", grad_or_zero(core.refine_mlp[0].bias)
        ),
        "grad_refine_mlp_2_weight": write_f32(
            out_dir / "ref_grad_refine_mlp_2_weight.f32", grad_or_zero(core.refine_mlp[2].weight)
        ),
        "grad_refine_mlp_2_bias": write_f32(
            out_dir / "ref_grad_refine_mlp_2_bias.f32", grad_or_zero(core.refine_mlp[2].bias)
        ),
        "grad_lambda_logit": write_f32(
            out_dir / "ref_grad_lambda_logit.f32", grad_or_zero(core.lambda_logit).reshape(1)
        ),
        "grad_scale_logit": write_f32(
            out_dir / "ref_grad_scale_logit.f32", grad_or_zero(core.scale_logit).reshape(1)
        ),
        "grad_dynamic_channel_scale_weight": write_f32(
            out_dir / "ref_grad_dynamic_channel_scale_weight.f32",
            grad_or_zero(core.dynamic_channel_scale_proj.weight),
        ),
        "grad_dynamic_channel_scale_bias": write_f32(
            out_dir / "ref_grad_dynamic_channel_scale_bias.f32",
            grad_or_zero(core.dynamic_channel_scale_proj.bias),
        ),
        "grad_memory_key_weight": write_f32(
            out_dir / "ref_grad_memory_key_weight.f32", grad_or_zero(core.memory_key.weight)
        ),
        "grad_memory_value_weight": write_f32(
            out_dir / "ref_grad_memory_value_weight.f32", grad_or_zero(core.memory_value.weight)
        ),
        "grad_memory_decay_weight": write_f32(
            out_dir / "ref_grad_memory_decay_weight.f32", grad_or_zero(core.memory_decay_proj.weight)
        ),
        "grad_memory_gate_weight": write_f32(
            out_dir / "ref_grad_memory_gate_weight.f32", grad_or_zero(core.memory_gate.weight)
        ),
        "grad_memory_gate_bias": write_f32(
            out_dir / "ref_grad_memory_gate_bias.f32", grad_or_zero(core.memory_gate.bias)
        ),
        "grad_memory_out_weight": write_f32(
            out_dir / "ref_grad_memory_out_weight.f32", grad_or_zero(core.memory_out.weight)
        ),
        "grad_memory_write_scale_logit": write_f32(
            out_dir / "ref_grad_memory_write_scale_logit.f32",
            grad_or_zero(core.memory_write_scale_logit).reshape(1),
        ),
    }

    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print(
        "exported_fpm_core_backward_fixture "
        f"dir={out_dir} batch={b} seq_len={t} d_model={d} boundary_mode={args.boundary_mode} "
        f"u_next_rms={float(u_next.float().pow(2).mean().sqrt().detach().cpu()):.8f} "
        f"grad_u_rms={float(grad_or_zero(u).float().pow(2).mean().sqrt().detach().cpu()):.8f} "
        f"grad_memory_boundary_rms={float(grad_or_zero(memory_boundary).float().pow(2).mean().sqrt().detach().cpu()):.8f}"
    )


if __name__ == "__main__":
    main()
