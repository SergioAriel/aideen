from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def write_f32(path: Path, tensor: torch.Tensor) -> dict[str, object]:
    arr = tensor.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)
    return {"file": path.name, "shape": list(arr.shape), "dtype": "f32"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export deterministic cross-entropy loss fixture.")
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/fpm_loss"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    b, t, v = args.batch_size, args.seq_len, args.vocab_size
    logits = (torch.randn(b, t, v) * 3.0).requires_grad_(True)
    targets = torch.randint(0, v, (b, t), dtype=torch.long)
    loss_per_token = F.cross_entropy(logits.reshape(-1, v), targets.reshape(-1), reduction="none").reshape(b, t)
    loss = loss_per_token.mean().reshape(1)
    loss.backward()
    grad_logits = logits.grad.detach()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "meta": {"target": "fpm_loss", "seed": args.seed, "batch_size": b, "seq_len": t, "vocab_size": v},
        "inputs": {
            "logits": write_f32(out_dir / "input_logits.f32", logits),
            "targets": write_f32(out_dir / "input_targets.f32", targets.to(torch.float32)),
        },
        "weights": {},
        "reference": {
            "loss_per_token": write_f32(out_dir / "ref_loss_per_token.f32", loss_per_token),
            "loss": write_f32(out_dir / "ref_loss.f32", loss),
            "grad_logits": write_f32(out_dir / "ref_grad_logits.f32", grad_logits),
        },
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(
        f"exported_fpm_loss_fixture dir={out_dir} batch={b} seq_len={t} "
        f"vocab={v} loss={float(loss.detach()):.8f}"
    )


if __name__ == "__main__":
    main()
