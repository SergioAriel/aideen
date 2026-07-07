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
    parser = argparse.ArgumentParser(description="Export deterministic logits/final_norm backward fixture.")
    parser.add_argument("--model-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_logits_backward"))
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
    model = module.AideenModel(cfg).to(device).eval()
    b, t, d = args.batch_size, args.seq_len, args.d_model
    proposal = torch.randn(b, t, d, device=device)
    u_star = torch.randn(b, t, d, device=device) * 0.08
    grad_logits = torch.randn(b, t, cfg.vocab_size, device=device) / float(b * t * cfg.vocab_size) ** 0.5

    model.zero_grad(set_to_none=True)
    proposal = proposal.detach().requires_grad_(True)
    u_star = u_star.detach().requires_grad_(True)
    z_star = proposal + u_star
    normed = model.final_norm(z_star)
    logits = model.lm_head(normed)
    objective = (logits * grad_logits).sum()
    objective.backward()
    grad_z_star = proposal.grad.detach()
    grad_u_star = u_star.grad.detach()
    grad_final_norm_weight = model.final_norm.weight.grad.detach()
    grad_embedding_weight = model.embedding.weight.grad.detach()

    z_grad_mismatch = float((grad_z_star - grad_u_star).abs().max().cpu())
    if z_grad_mismatch > 1.0e-7:
        raise RuntimeError(f"proposal/u_star grad mismatch: {z_grad_mismatch}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "meta": {
            "target": "fpm_logits_backward",
            "seed": args.seed,
            "batch_size": b,
            "seq_len": t,
            "d_model": d,
            "vocab_size": cfg.vocab_size,
        },
        "inputs": {
            "proposal": write_f32(out_dir / "input_proposal.f32", proposal),
            "u_star": write_f32(out_dir / "input_u_star.f32", u_star),
            "grad_logits": write_f32(out_dir / "input_grad_logits.f32", grad_logits),
        },
        "weights": {
            "final_norm_weight": write_f32(out_dir / "weight_final_norm.f32", model.final_norm.weight),
            "embedding_weight": write_f32(out_dir / "weight_embedding.f32", model.embedding.weight),
        },
        "reference": {
            "z_star": write_f32(out_dir / "ref_z_star.f32", z_star),
            "normed": write_f32(out_dir / "ref_normed.f32", normed),
            "logits": write_f32(out_dir / "ref_logits.f32", logits),
            "grad_z_star": write_f32(out_dir / "ref_grad_z_star.f32", grad_z_star),
            "grad_final_norm_weight": write_f32(out_dir / "ref_grad_final_norm_weight.f32", grad_final_norm_weight),
            "grad_embedding_weight": write_f32(out_dir / "ref_grad_embedding_weight.f32", grad_embedding_weight),
        },
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(
        "exported_fpm_logits_backward_fixture "
        f"dir={out_dir} batch={b} seq_len={t} d_model={d} vocab={cfg.vocab_size} "
        f"grad_z_rms={float(grad_z_star.float().pow(2).mean().sqrt().cpu()):.8f} "
        f"grad_embedding_rms={float(grad_embedding_weight.float().pow(2).mean().sqrt().cpu()):.8f}"
    )


if __name__ == "__main__":
    main()
