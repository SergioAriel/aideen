from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch


def torch_ref(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        tx = torch.from_numpy(x.astype(np.float32, copy=False))
        erf = torch.erf(tx).numpy().astype(np.float32)
        gelu = torch.nn.GELU()(tx).numpy().astype(np.float32)
    return erf, gelu


def erff_juffa_like(x: np.ndarray) -> np.ndarray:
    # Norbert Juffa-style single-precision erff structure adapted to portable f32 ops.
    # The CUDA original uses fmaf and ex2.approx; here we use float32 Horner + exp2.
    a = x.astype(np.float32)
    t = np.abs(a).astype(np.float32)
    s = (a * a).astype(np.float32)

    r_small = np.float32(-5.58853149e-4)
    r_small = (r_small * s + np.float32(4.90735564e-3)).astype(np.float32)
    r_small = (r_small * s + np.float32(-2.67030653e-2)).astype(np.float32)
    r_small = (r_small * s + np.float32(1.12799220e-1)).astype(np.float32)
    r_small = (r_small * s + np.float32(-3.76123011e-1)).astype(np.float32)
    r_small = (r_small * s + np.float32(1.28379121e-1)).astype(np.float32)
    r_small = (r_small * a + a).astype(np.float32)

    r = np.float32(2.58907676e-5)
    r = (r * t + np.float32(-5.64874616e-4)).astype(np.float32)
    u = np.float32(5.66795561e-3)
    u = (u * t + np.float32(-3.51759829e-2)).astype(np.float32)
    r = (r * s + u).astype(np.float32)
    r = (r * t + np.float32(1.54329389e-1)).astype(np.float32)
    r = (r * t + np.float32(9.15674746e-1)).astype(np.float32)
    r = (r * t + np.float32(6.28459513e-1)).astype(np.float32)
    r = (r * t + t).astype(np.float32)
    tail = (np.float32(1.0) - np.exp2(-r.astype(np.float32)).astype(np.float32)).astype(np.float32)
    r_large = np.copysign(tail, a).astype(np.float32)
    return np.where(t > np.float32(1.0), r_large, r_small).astype(np.float32)


def erff_fdlibm_small_mid(x: np.ndarray) -> np.ndarray:
    # fdlibm/musl style rational approximations for |x| <= 1.25, plus saturated tails.
    # This is intentionally a candidate, not accepted until metrics pass.
    a = x.astype(np.float32)
    ax = np.abs(a).astype(np.float32)
    sign = np.sign(a).astype(np.float32)

    pp0 = np.float32(1.2837916709551256e-01)
    pp1 = np.float32(-3.2504210724700150e-01)
    pp2 = np.float32(-2.8481749575598510e-02)
    pp3 = np.float32(-5.7702702964894416e-03)
    pp4 = np.float32(-2.3763016656650163e-05)
    qq1 = np.float32(3.9791722395915535e-01)
    qq2 = np.float32(6.5022249988767294e-02)
    qq3 = np.float32(5.0813062818757656e-03)
    qq4 = np.float32(1.3249473800432164e-04)
    qq5 = np.float32(-3.9602282787753681e-06)
    z = (ax * ax).astype(np.float32)
    r = (((pp4 * z + pp3) * z + pp2) * z + pp1) * z + pp0
    s = (((((qq5 * z + qq4) * z + qq3) * z + qq2) * z + qq1) * z + np.float32(1.0))
    small = (a + a * (r / s)).astype(np.float32)

    erx = np.float32(8.45062911510467529297e-01)
    pa0 = np.float32(-2.3621185607526594e-03)
    pa1 = np.float32(4.1485611868374833e-01)
    pa2 = np.float32(-3.7220787603570132e-01)
    pa3 = np.float32(3.1834661990116175e-01)
    pa4 = np.float32(-1.1089469428239668e-01)
    pa5 = np.float32(3.5478304325618236e-02)
    pa6 = np.float32(-2.1663755948687908e-03)
    qa1 = np.float32(1.0642088040084423e-01)
    qa2 = np.float32(5.4039791770217105e-01)
    qa3 = np.float32(7.1828654414196266e-02)
    qa4 = np.float32(1.2617121980876164e-01)
    qa5 = np.float32(1.3637083912029051e-02)
    qa6 = np.float32(1.1984499846799107e-02)
    s1 = (ax - np.float32(1.0)).astype(np.float32)
    p = ((((((pa6 * s1 + pa5) * s1 + pa4) * s1 + pa3) * s1 + pa2) * s1 + pa1) * s1 + pa0)
    q = ((((((qa6 * s1 + qa5) * s1 + qa4) * s1 + qa3) * s1 + qa2) * s1 + qa1) * s1 + np.float32(1.0))
    mid = (sign * (erx + p / q)).astype(np.float32)

    # For GELU, x/sqrt(2) is usually moderate. Tails beyond 1.25 are already close.
    # This candidate deliberately uses torch-like saturation shape poorly for large ranges;
    # metrics should tell us if it is unacceptable.
    tail = np.copysign(np.float32(1.0) - np.exp(-(ax * ax)).astype(np.float32) * np.float32(0.1), a).astype(np.float32)
    return np.where(ax < np.float32(0.84375), small, np.where(ax < np.float32(1.25), mid, tail)).astype(np.float32)


def gelu_from_erf(x: np.ndarray, erf: np.ndarray) -> np.ndarray:
    return (np.float32(0.5) * x * (np.float32(1.0) + erf)).astype(np.float32)


def report(name: str, got: np.ndarray, ref: np.ndarray) -> None:
    diff = (got - ref).astype(np.float32)
    abs_diff = np.abs(diff)
    i = int(np.argmax(abs_diff.reshape(-1)))
    print(
        f"{name} max_abs={float(abs_diff.max()):.8e} "
        f"rms={float(np.sqrt(np.mean(diff * diff))):.8e} "
        f"max_index={i} x_at_max={float(xs.reshape(-1)[i]):.8f} "
        f"got={float(got.reshape(-1)[i]):.8f} ref={float(ref.reshape(-1)[i]):.8f}"
    )


def make_inputs() -> np.ndarray:
    rng = np.random.default_rng(0)
    grid = np.concatenate([
        np.linspace(-8.0, 8.0, 20001, dtype=np.float32),
        np.linspace(-3.0, 3.0, 20001, dtype=np.float32),
        rng.normal(0.0, 1.0, size=20000).astype(np.float32),
        rng.normal(0.0, 3.0, size=20000).astype(np.float32),
    ])
    return grid.astype(np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare erf/GELU candidates against PyTorch exact GELU.")
    parser.parse_args()
    xs = make_inputs()
    erf_ref, gelu_ref = torch_ref(xs)
    z = (xs / np.float32(math.sqrt(2.0))).astype(np.float32)
    for name, fn in [("juffa_like", erff_juffa_like), ("fdlibm_small_mid", erff_fdlibm_small_mid)]:
        erf = fn(z)
        gelu = gelu_from_erf(xs, erf)
        report(f"{name}_erf", erf, erf_ref if False else torch_ref(z)[0])
        report(f"{name}_gelu", gelu, gelu_ref)
