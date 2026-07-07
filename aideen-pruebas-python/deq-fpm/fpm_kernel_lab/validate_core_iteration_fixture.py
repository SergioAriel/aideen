from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_entry(root: Path, table: dict, key: str) -> np.ndarray:
    entry = table[key]
    arr = np.fromfile(root / entry["file"], dtype=np.float32)
    expected = int(np.prod(entry["shape"], dtype=np.int64))
    if arr.size != expected:
        raise ValueError(f"{key}: expected {expected} values, got {arr.size}")
    return arr.reshape(entry["shape"])


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def gelu(x: np.ndarray) -> np.ndarray:
    erf = np.vectorize(math.erf, otypes=[np.float32])
    y = 0.5 * x * (1.0 + erf(x / np.float32(math.sqrt(2.0))))
    return y.astype(np.float32)


def rms_norm(x: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    y = x / np.sqrt(np.mean(x.astype(np.float32) * x.astype(np.float32), axis=-1, keepdims=True) + 1.0e-6)
    if weight is not None:
        y = y * weight.reshape((1,) * (y.ndim - 1) + (-1,))
    return y.astype(np.float32)


def linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    y = np.einsum("btd,od->bto", x, weight, dtype=np.float32)
    if bias is not None:
        y = y + bias.reshape(1, 1, -1)
    return y.astype(np.float32)


def causal_depthwise(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    b, t, d = x.shape
    kernel = weight.shape[-1]
    out = np.zeros_like(x)
    w = weight.reshape(d, kernel)
    for ti in range(t):
        for ki in range(kernel):
            src_t = ti - (kernel - 1 - ki)
            if src_t >= 0:
                out[:, ti, :] += x[:, src_t, :] * w[:, ki].reshape(1, d)
    return out.astype(np.float32)


def memory_scan(meta: dict, inputs: dict[str, np.ndarray], weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    u = inputs["u"]
    proposal = inputs["proposal"]
    context = inputs["context"]
    state = inputs["memory_boundary"].copy()
    source = rms_norm(proposal + u) + rms_norm(context)
    key = softplus(linear(source, weights["memory_key_weight"]))
    value = np.tanh(linear(source, weights["memory_value_weight"]))
    decay_raw = sigmoid(linear(source, weights["memory_decay_weight"]))
    decay = meta["memory_decay_min"] + (meta["memory_decay_max"] - meta["memory_decay_min"]) * decay_raw
    gate = sigmoid(linear(source, weights["memory_gate_weight"], weights["memory_gate_bias"]))
    write_scale = sigmoid(weights["memory_write_scale_logit"])[0].astype(np.float32)
    states = []
    reads = []
    for ti in range(u.shape[1]):
        state = decay[:, ti, :] * state + write_scale * key[:, ti, :] * value[:, ti, :]
        states.append(state.copy())
        reads.append(gate[:, ti, :] * linear(rms_norm(state[:, None, :], weights["norm_mem_weight"]), weights["memory_out_weight"])[:, 0, :])
    memory_seq = np.stack(states, axis=1).astype(np.float32)
    read_seq = (meta["memory_scale"] * np.stack(reads, axis=1)).astype(np.float32)
    return read_seq, memory_seq


def core_iteration(meta: dict, inputs: dict[str, np.ndarray], weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    u = inputs["u"]
    proposal = inputs["proposal"]
    x = inputs["x"]
    context = inputs["context"]
    un = rms_norm(u, weights["norm_u_weight"])
    pn = rms_norm(proposal, weights["norm_p_weight"])
    xn = rms_norm(x, weights["norm_x_weight"])
    memory_read, memory_seq = memory_scan(meta, inputs, weights)
    u_local = causal_depthwise(un, weights["u_conv_weight"])
    u_branch = linear(un + u_local, weights["u_proj_weight"])
    p_branch = linear(pn, weights["p_proj_weight"])
    x_branch = linear(xn, weights["x_proj_weight"])
    h = rms_norm(u_branch) + rms_norm(p_branch) + rms_norm(x_branch) + rms_norm(context)
    hidden = gelu(linear(h, weights["refine_mlp_0_weight"], weights["refine_mlp_0_bias"]))
    raw = linear(hidden, weights["refine_mlp_2_weight"], weights["refine_mlp_2_bias"])
    raw_rms = np.maximum(np.sqrt(np.mean(raw.astype(np.float32) * raw.astype(np.float32), axis=-1, keepdims=True)), 1.0e-6)
    direction = (raw / raw_rms).astype(np.float32)
    lam = sigmoid(weights["lambda_logit"])[0].astype(np.float32)
    base_scale = sigmoid(weights["scale_logit"])[0].astype(np.float32)
    h_mean = np.mean(h, axis=1, keepdims=True)
    channel_logits = linear(h_mean, weights["dynamic_channel_scale_weight"], weights["dynamic_channel_scale_bias"])
    scale_range = np.float32(meta["refine_scale_range"])
    scale_factor = (1.0 - scale_range) + (2.0 * scale_range * sigmoid(channel_logits))
    scale = (base_scale * scale_factor).astype(np.float32)
    candidate_u = lam * u + scale * direction + memory_read
    u_next = (1.0 - meta["deq_beta"]) * u + meta["deq_beta"] * candidate_u
    return u_next.astype(np.float32), memory_seq


def report(name: str, got: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> bool:
    diff = got - ref
    abs_diff = np.abs(diff)
    max_i = int(np.argmax(abs_diff.reshape(-1)))
    ok = bool(np.all(abs_diff <= atol + rtol * np.abs(ref)))
    print(
        f"{name}_ok={int(ok)} {name}_max_abs={float(abs_diff.max()):.8e} "
        f"{name}_rms={float(np.sqrt(np.mean(diff * diff))):.8e} {name}_max_index={max_i}"
    )
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FPM core-iteration fixture with standalone NumPy equations.")
    parser.add_argument("fixture_dir", type=Path)
    parser.add_argument("--atol", type=float, default=1.0e-5)
    parser.add_argument("--rtol", type=float, default=1.0e-4)
    args = parser.parse_args()

    manifest = json.loads((args.fixture_dir / "manifest.json").read_text())
    meta = manifest["meta"]
    inputs = {key: load_entry(args.fixture_dir, manifest["inputs"], key) for key in manifest["inputs"]}
    weights = {key: load_entry(args.fixture_dir, manifest["weights"], key) for key in manifest["weights"]}
    refs = {key: load_entry(args.fixture_dir, manifest["reference"], key) for key in manifest["reference"]}
    u_next, memory_seq = core_iteration(meta, inputs, weights)
    ok_u = report("u_next", u_next, refs["u_next"], args.atol, args.rtol)
    ok_m = report("memory_seq", memory_seq, refs["memory_seq"], args.atol, args.rtol)
    if not (ok_u and ok_m):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
