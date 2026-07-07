from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def write_f32(path: Path, array: np.ndarray) -> dict[str, object]:
    arr = np.asarray(array, dtype=np.float32).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path)
    return {"file": path.name, "shape": [int(arr.size)], "dtype": "f32"}


def make_inputs(seed: int, n_random: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = [
        np.linspace(-8.0, 8.0, 20001, dtype=np.float32),
        np.linspace(-3.0, 3.0, 20001, dtype=np.float32),
        rng.normal(0.0, 1.0, size=n_random).astype(np.float32),
        rng.normal(0.0, 3.0, size=n_random).astype(np.float32),
        np.asarray([-20.0, -12.0, -8.0, -6.0, -4.0, -2.0, -1.0, -0.0, 0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0], dtype=np.float32),
    ]
    return np.concatenate(values).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export erf/GELU fixture against PyTorch exact GELU.")
    parser.add_argument("--out-dir", type=Path, default=Path("fixtures/erf_gelu"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-random", type=int, default=20000)
    args = parser.parse_args()

    x = make_inputs(args.seed, args.n_random)
    tx = torch.from_numpy(x)
    z = tx / math.sqrt(2.0)
    with torch.no_grad():
        ref_erf = torch.erf(z).numpy().astype(np.float32)
        ref_gelu = torch.nn.GELU()(tx).numpy().astype(np.float32)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "meta": {"seed": args.seed, "n": int(x.size), "target": "erf_gelu"},
        "inputs": {"x": write_f32(out_dir / "input_x.f32", x)},
        "reference": {
            "erf_x_over_sqrt2": write_f32(out_dir / "ref_erf_x_over_sqrt2.f32", ref_erf),
            "gelu": write_f32(out_dir / "ref_gelu.f32", ref_gelu),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"exported_erf_gelu_fixture dir={out_dir} n={x.size} seed={args.seed}")


if __name__ == "__main__":
    main()
