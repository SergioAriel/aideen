from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_array(base: Path, entry: dict) -> np.ndarray:
    arr = np.fromfile(base / entry["file"], dtype=np.float32)
    return arr.reshape(entry["shape"])


def rms_normalize(x: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True) + eps).astype(np.float32)
    return (x / rms).astype(np.float32)


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    y = np.matmul(x, weight.T).astype(np.float32)
    return y if bias is None else (y + bias).astype(np.float32)


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))).astype(np.float32) + np.maximum(x, 0).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def run_fixture(base: Path, manifest: dict) -> tuple[np.ndarray, np.ndarray]:
    meta = manifest["meta"]
    inputs = manifest["inputs"]
    weights = manifest["weights"]
    u = load_array(base, inputs["u"])
    proposal = load_array(base, inputs["proposal"])
    context = load_array(base, inputs["context"])
    state = load_array(base, inputs["memory_boundary"]).copy()

    source = rms_normalize(proposal + u) + rms_normalize(context)
    key = softplus(linear(source, load_array(base, weights["memory_key_weight"])))
    value = np.tanh(linear(source, load_array(base, weights["memory_value_weight"]))).astype(np.float32)
    decay_raw = sigmoid(linear(source, load_array(base, weights["memory_decay_weight"])))
    decay = (meta["memory_decay_min"] + (meta["memory_decay_max"] - meta["memory_decay_min"]) * decay_raw).astype(np.float32)
    gate = sigmoid(linear(source, load_array(base, weights["memory_gate_weight"]), load_array(base, weights["memory_gate_bias"])))
    write_scale = sigmoid(load_array(base, weights["memory_write_scale_logit"]))[0]
    out_weight = load_array(base, weights["memory_out_weight"])
    norm_weight = load_array(base, weights["norm_mem_weight"])

    states = []
    reads = []
    for t in range(u.shape[1]):
        state = (decay[:, t, :] * state + write_scale * key[:, t, :] * value[:, t, :]).astype(np.float32)
        states.append(state.copy())
        normed_state = (rms_normalize(state) * norm_weight).astype(np.float32)
        read = (gate[:, t, :] * linear(normed_state, out_weight)).astype(np.float32)
        reads.append(read)

    memory_seq = np.stack(states, axis=1).astype(np.float32)
    read_seq = (float(meta["memory_scale"]) * np.stack(reads, axis=1)).astype(np.float32)
    return read_seq, memory_seq


def metric(name: str, diff: np.ndarray) -> str:
    return f"{name}_max_abs={float(np.max(np.abs(diff))):.8g} {name}_rms={float(np.sqrt(np.mean(diff.astype(np.float32) ** 2))):.8g}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FPM memory scan fixture with a standalone NumPy reference.")
    parser.add_argument("fixture_dir", type=Path)
    parser.add_argument("--atol", type=float, default=1.0e-5)
    parser.add_argument("--rtol", type=float, default=1.0e-4)
    args = parser.parse_args()

    manifest = json.loads((args.fixture_dir / "manifest.json").read_text(encoding="utf-8"))
    read_seq, memory_seq = run_fixture(args.fixture_dir, manifest)
    ref_read = load_array(args.fixture_dir, manifest["reference"]["read_seq"])
    ref_memory = load_array(args.fixture_dir, manifest["reference"]["memory_seq"])
    read_ok = np.allclose(read_seq, ref_read, atol=args.atol, rtol=args.rtol)
    memory_ok = np.allclose(memory_seq, ref_memory, atol=args.atol, rtol=args.rtol)
    print(
        "validate_fpm_memory_scan_fixture "
        f"read_ok={int(read_ok)} memory_ok={int(memory_ok)} "
        + metric("read", read_seq - ref_read)
        + " "
        + metric("memory", memory_seq - ref_memory)
    )
    if not (read_ok and memory_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
