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


def batch_mask(mask: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    view = mask.reshape(mask.shape[0], *([1] * (x.ndim - 1)))
    return torch.where(view, x, y)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export deterministic full FPM solve fixture from tokens.")
    parser.add_argument("--model-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_full_solve"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--deq-iters", type=int, default=8)
    parser.add_argument("--deq-tol", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--boundary-mode", choices=("random", "zero"), default="random")
    parser.add_argument("--phantom-steps", type=int, default=1)
    args = parser.parse_args()
    if args.phantom_steps < 1:
        raise SystemExit("--phantom-steps must be >= 1")

    model_file = args.model_file or (Path(__file__).resolve().parent.parent / "aideen-memory-deq.py")
    module = load_model_module(model_file.resolve())
    device = module.choose_device(args.device)
    torch.manual_seed(args.seed)
    cfg = module.AideenConfig(d_model=args.d_model, deq_iters=args.deq_iters, deq_tol=args.deq_tol)
    model = module.AideenModel(cfg).to(device).eval()
    core = model.core
    b, t, d = args.batch_size, args.seq_len, args.d_model
    tokens = torch.randint(0, cfg.vocab_size, (b, t), device=device, dtype=torch.long)
    targets = torch.randint(0, cfg.vocab_size, (b, t), device=device, dtype=torch.long)
    if args.boundary_mode == "random":
        memory_boundary = torch.randn(b, d, device=device) * 0.1
    else:
        memory_boundary = torch.zeros(b, d, device=device)
    boundary = module.MemoryState(state=memory_boundary)

    with torch.no_grad():
        x = model.embedding(tokens)
        proposal = model.proposal(x)
        context = core.precompute_context(proposal, x)
        u0 = torch.zeros_like(proposal)
        memory_seq = torch.zeros_like(u0)
        lowest_u = u0.clone()
        lowest_memory_seq = memory_seq.clone()
        lowest_abs = torch.full((b,), float("inf"), device=device)
        lowest_step = torch.zeros((b,), device=device)
        final_step = 0
        u = u0
        for step in range(1, args.deq_iters + 1):
            u_next, memory_seq_next = core(u, proposal, x, precomputed_context=context, memory_boundary=boundary)
            joint_diff = torch.cat([u_next - u, memory_seq_next - memory_seq], dim=-1)
            abs_diff = joint_diff.reshape(b, -1).norm(dim=1)
            is_lowest = abs_diff < lowest_abs
            lowest_u = batch_mask(is_lowest, u_next, lowest_u)
            lowest_memory_seq = batch_mask(is_lowest, memory_seq_next, lowest_memory_seq)
            lowest_abs = torch.where(is_lowest, abs_diff, lowest_abs)
            lowest_step = torch.where(is_lowest, torch.full_like(lowest_step, float(step)), lowest_step)
            u = u_next
            memory_seq = memory_seq_next
            final_step = step
            if float(abs_diff.max().detach().cpu()) < args.deq_tol:
                break

        def fixed_point_fn(joint: torch.Tensor) -> torch.Tensor:
            uj, _mj = joint.chunk(2, dim=-1)
            un, mn = core(uj, proposal, x, precomputed_context=context, memory_boundary=boundary)
            return torch.cat([un, mn], dim=-1)

        z0 = torch.cat([u0, torch.zeros_like(u0)], dim=-1)
        deq = module.get_deq(
            f_solver=cfg.deq_f_solver,
            b_solver=cfg.deq_b_solver,
            f_max_iter=cfg.deq_iters,
            b_max_iter=cfg.deq_iters,
            f_tol=cfg.deq_tol,
        )
        deq.eval()
        joint_out, _info = deq(fixed_point_fn, z0, solver_kwargs={"f_max_iter": cfg.deq_iters, "f_tol": cfg.deq_tol})
        joint_star = joint_out[-1] if isinstance(joint_out, (list, tuple)) else joint_out
        deq_u, deq_memory_seq = joint_star.chunk(2, dim=-1)
        torchdeq_u_max_abs = float((deq_u - lowest_u).abs().max().detach().cpu())
        torchdeq_memory_max_abs = float((deq_memory_seq - lowest_memory_seq).abs().max().detach().cpu())
        z_star = proposal + lowest_u
        logits = model.lm_head(model.final_norm(z_star))
        loss_per_token = torch.nn.functional.cross_entropy(
            logits.reshape(-1, cfg.vocab_size),
            targets.reshape(-1),
            reduction="none",
        ).reshape(b, t)
        loss = loss_per_token.mean().reshape(1)
        train_u_star = lowest_u
        train_memory_seq = lowest_memory_seq
        for _ in range(args.phantom_steps):
            train_u_star, train_memory_seq = core(
                train_u_star,
                proposal,
                x,
                precomputed_context=context,
                memory_boundary=boundary,
            )
        train_z_star = proposal + train_u_star
        train_logits = model.lm_head(model.final_norm(train_z_star))
        train_loss_per_token = torch.nn.functional.cross_entropy(
            train_logits.reshape(-1, cfg.vocab_size),
            targets.reshape(-1),
            reduction="none",
        ).reshape(b, t)
        train_loss = train_loss_per_token.mean().reshape(1)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "meta": {
            "target": "fpm_full_solve",
            "seed": args.seed,
            "batch_size": b,
            "seq_len": t,
            "d_model": d,
            "vocab_size": cfg.vocab_size,
            "mlp_mult": cfg.mlp_mult,
            "proposal_kernel_size": cfg.proposal_kernel_size,
            "refine_kernel_size": cfg.refine_kernel_size,
            "deq_beta": cfg.deq_beta,
            "deq_iters": args.deq_iters,
            "deq_tol": args.deq_tol,
            "refine_scale_range": cfg.refine_scale_range,
            "memory_scale": cfg.memory_scale,
            "memory_decay_min": cfg.memory_decay_min,
            "memory_decay_max": cfg.memory_decay_max,
            "boundary_mode": args.boundary_mode,
            "solver_return": "lowest_abs_per_batch",
            "phantom_steps": args.phantom_steps,
            "manual_final_step": final_step,
        },
        "inputs": {
            "tokens": write_f32(out_dir / "input_tokens.f32", tokens.to(torch.float32)),
            "targets": write_f32(out_dir / "input_targets.f32", targets.to(torch.float32)),
            "memory_boundary": write_f32(out_dir / "input_memory_boundary.f32", memory_boundary),
        },
        "weights": {},
        "reference": {},
    }
    p = model.proposal
    manifest["weights"] = {
        "embedding_weight": write_f32(out_dir / "weight_embedding.f32", model.embedding.weight),
        "proposal_norm_weight": write_f32(out_dir / "weight_proposal_norm.f32", p.norm.weight),
        "proposal_conv_weight": write_f32(out_dir / "weight_proposal_conv.f32", p.conv.weight.reshape(d, cfg.proposal_kernel_size)),
        "proposal_point_weight": write_f32(out_dir / "weight_proposal_point.f32", p.point.weight),
        "proposal_mlp_0_weight": write_f32(out_dir / "weight_proposal_mlp_0.f32", p.mlp[0].weight),
        "proposal_mlp_0_bias": write_f32(out_dir / "bias_proposal_mlp_0.f32", p.mlp[0].bias),
        "proposal_mlp_2_weight": write_f32(out_dir / "weight_proposal_mlp_2.f32", p.mlp[2].weight),
        "proposal_mlp_2_bias": write_f32(out_dir / "bias_proposal_mlp_2.f32", p.mlp[2].bias),
        "proposal_out_norm_weight": write_f32(out_dir / "weight_proposal_out_norm.f32", p.out_norm.weight),
        "final_norm_weight": write_f32(out_dir / "weight_final_norm.f32", model.final_norm.weight),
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
        "dynamic_channel_scale_weight": write_f32(out_dir / "weight_dynamic_channel_scale.f32", core.dynamic_channel_scale_proj.weight),
        "dynamic_channel_scale_bias": write_f32(out_dir / "bias_dynamic_channel_scale.f32", core.dynamic_channel_scale_proj.bias),
        "memory_key_weight": write_f32(out_dir / "weight_memory_key.f32", core.memory_key.weight),
        "memory_value_weight": write_f32(out_dir / "weight_memory_value.f32", core.memory_value.weight),
        "memory_decay_weight": write_f32(out_dir / "weight_memory_decay.f32", core.memory_decay_proj.weight),
        "memory_gate_weight": write_f32(out_dir / "weight_memory_gate.f32", core.memory_gate.weight),
        "memory_gate_bias": write_f32(out_dir / "bias_memory_gate.f32", core.memory_gate.bias),
        "memory_out_weight": write_f32(out_dir / "weight_memory_out.f32", core.memory_out.weight),
        "memory_write_scale_logit": write_f32(out_dir / "scalar_memory_write_scale_logit.f32", core.memory_write_scale_logit.reshape(1)),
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
        "deq_beta": write_scalar(out_dir / "scalar_deq_beta.f32", cfg.deq_beta),
        "refine_scale_range": write_scalar(out_dir / "scalar_refine_scale_range.f32", cfg.refine_scale_range),
    }
    manifest["reference"] = {
        "x": write_f32(out_dir / "ref_x.f32", x),
        "proposal": write_f32(out_dir / "ref_proposal.f32", proposal),
        "context": write_f32(out_dir / "ref_context.f32", context),
        "z_star": write_f32(out_dir / "ref_z_star.f32", z_star),
        "logits": write_f32(out_dir / "ref_logits.f32", logits),
        "loss_per_token": write_f32(out_dir / "ref_loss_per_token.f32", loss_per_token),
        "loss": write_f32(out_dir / "ref_loss.f32", loss),
        "u_star": write_f32(out_dir / "ref_u_star.f32", lowest_u),
        "memory_seq_star": write_f32(out_dir / "ref_memory_seq_star.f32", lowest_memory_seq),
        "memory_state_out": write_f32(out_dir / "ref_memory_state_out.f32", lowest_memory_seq[:, -1, :]),
        "lowest_abs": write_f32(out_dir / "ref_lowest_abs.f32", lowest_abs),
        "lowest_step": write_f32(out_dir / "ref_lowest_step.f32", lowest_step),
        "train_u_star": write_f32(out_dir / "ref_train_u_star.f32", train_u_star),
        "train_memory_seq_star": write_f32(out_dir / "ref_train_memory_seq_star.f32", train_memory_seq),
        "train_z_star": write_f32(out_dir / "ref_train_z_star.f32", train_z_star),
        "train_logits": write_f32(out_dir / "ref_train_logits.f32", train_logits),
        "train_loss_per_token": write_f32(out_dir / "ref_train_loss_per_token.f32", train_loss_per_token),
        "train_loss": write_f32(out_dir / "ref_train_loss.f32", train_loss),
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(
        "exported_fpm_full_solve_fixture "
        f"dir={out_dir} batch={b} seq_len={t} d_model={d} deq_iters={args.deq_iters} final_step={final_step} "
        f"torchdeq_u_max_abs={torchdeq_u_max_abs:.8e} torchdeq_memory_max_abs={torchdeq_memory_max_abs:.8e} "
        f"proposal_rms={float(proposal.float().pow(2).mean().sqrt().cpu()):.8f} "
        f"u_star_rms={float(lowest_u.float().pow(2).mean().sqrt().cpu()):.8f}"
    )
    if torchdeq_u_max_abs > 1.0e-6 or torchdeq_memory_max_abs > 1.0e-6:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
