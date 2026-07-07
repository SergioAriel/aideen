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
    parser = argparse.ArgumentParser(description="Export deterministic FPM logits fixture from Python reference.")
    parser.add_argument("--model-file", type=Path, default=Path("../aideen-memory-deq.py"))
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_logits"))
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
    proposal = torch.randn(b, t, d, device=device)
    u_star = torch.randn(b, t, d, device=device) * 0.08
    with torch.no_grad():
        z_star = proposal + u_star
        normed = model.final_norm(z_star)
        logits = model.lm_head(normed)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "meta": {
            "target": "fpm_logits",
            "seed": args.seed,
            "batch_size": b,
            "seq_len": t,
            "d_model": d,
            "vocab_size": cfg.vocab_size,
        },
        "inputs": {
            "proposal": write_f32(out_dir / "input_proposal.f32", proposal),
            "u_star": write_f32(out_dir / "input_u_star.f32", u_star),
        },
        "weights": {
            "final_norm_weight": write_f32(out_dir / "weight_final_norm.f32", model.final_norm.weight),
            "embedding_weight": write_f32(out_dir / "weight_embedding.f32", model.embedding.weight),
        },
        "reference": {
            "z_star": write_f32(out_dir / "ref_z_star.f32", z_star),
            "logits": write_f32(out_dir / "ref_logits.f32", logits),
        },
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(
        "exported_fpm_logits_fixture "
        f"dir={out_dir} batch={b} seq_len={t} d_model={d} vocab={cfg.vocab_size} "
        f"z_star_rms={float(z_star.float().pow(2).mean().sqrt().cpu()):.8f} "
        f"logits_rms={float(logits.float().pow(2).mean().sqrt().cpu()):.8f}"
    )


if __name__ == "__main__":
    main()
