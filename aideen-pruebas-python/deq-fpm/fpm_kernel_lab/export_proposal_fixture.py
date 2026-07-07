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
    parser = argparse.ArgumentParser(description="Export deterministic FPM proposal fixture from Python reference.")
    parser.add_argument("--model-file", type=Path, default=Path("../aideen-memory-deq.py"))
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_proposal"))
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
    model = module.AideenModel(cfg).to(device).eval()
    b, t, d = args.batch_size, args.seq_len, args.d_model
    tokens = torch.randint(0, cfg.vocab_size, (b, t), device=device, dtype=torch.long)
    with torch.no_grad():
        x = model.embedding(tokens)
        proposal = model.proposal(x)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    token_f32 = tokens.to(torch.float32)
    manifest: dict[str, object] = {
        "meta": {
            "target": "fpm_proposal",
            "seed": args.seed,
            "batch_size": b,
            "seq_len": t,
            "d_model": d,
            "vocab_size": cfg.vocab_size,
            "mlp_mult": cfg.mlp_mult,
            "proposal_kernel_size": cfg.proposal_kernel_size,
        },
        "inputs": {
            "tokens": write_f32(out_dir / "input_tokens.f32", token_f32),
        },
        "weights": {
            "embedding_weight": write_f32(out_dir / "weight_embedding.f32", model.embedding.weight),
            "proposal_norm_weight": write_f32(out_dir / "weight_proposal_norm.f32", model.proposal.norm.weight),
            "proposal_conv_weight": write_f32(out_dir / "weight_proposal_conv.f32", model.proposal.conv.weight.reshape(d, cfg.proposal_kernel_size)),
            "proposal_point_weight": write_f32(out_dir / "weight_proposal_point.f32", model.proposal.point.weight),
            "proposal_mlp_0_weight": write_f32(out_dir / "weight_proposal_mlp_0.f32", model.proposal.mlp[0].weight),
            "proposal_mlp_0_bias": write_f32(out_dir / "bias_proposal_mlp_0.f32", model.proposal.mlp[0].bias),
            "proposal_mlp_2_weight": write_f32(out_dir / "weight_proposal_mlp_2.f32", model.proposal.mlp[2].weight),
            "proposal_mlp_2_bias": write_f32(out_dir / "bias_proposal_mlp_2.f32", model.proposal.mlp[2].bias),
            "proposal_out_norm_weight": write_f32(out_dir / "weight_proposal_out_norm.f32", model.proposal.out_norm.weight),
        },
        "reference": {
            "x": write_f32(out_dir / "ref_x.f32", x),
            "proposal": write_f32(out_dir / "ref_proposal.f32", proposal),
        },
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(
        "exported_fpm_proposal_fixture "
        f"dir={out_dir} batch={b} seq_len={t} d_model={d} "
        f"x_rms={float(x.float().pow(2).mean().sqrt().cpu()):.8f} "
        f"proposal_rms={float(proposal.float().pow(2).mean().sqrt().cpu()):.8f}"
    )


if __name__ == "__main__":
    main()
