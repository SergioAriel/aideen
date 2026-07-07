from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    batch: int
    seq_len: int
    d_model: int
    seed: int
    boundary: str


def run(cmd: list[str], cwd: Path) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    root = Path(__file__).resolve().parent
    default_python = root.parent / ".venv" / "bin" / "python"
    parser = argparse.ArgumentParser(
        description="Run deterministic full forward validation for migrated FPM WGSL kernels."
    )
    parser.add_argument("--python", default=str(default_python))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--keep-fixtures", action="store_true")
    parser.add_argument(
        "--clean-target",
        action="store_true",
        help="Remove rust_runner/target after validation. Defaults to keeping it for faster iteration.",
    )
    args = parser.parse_args()

    cases = [
        Case(batch=1, seq_len=1, d_model=16, seed=0, boundary="zero"),
        Case(batch=2, seq_len=16, d_model=32, seed=0, boundary="random"),
        Case(batch=8, seq_len=128, d_model=128, seed=0, boundary="random"),
        Case(batch=8, seq_len=128, d_model=128, seed=1, boundary="random"),
        Case(batch=8, seq_len=128, d_model=128, seed=2, boundary="zero"),
    ]
    fixtures = root / "fixtures" / "full_forward_matrix"
    shutil.rmtree(fixtures, ignore_errors=True)

    try:
        for case in cases:
            out = fixtures / (
                f"b{case.batch}_t{case.seq_len}_d{case.d_model}_"
                f"seed{case.seed}_{case.boundary}"
            )
            print(
                "===== "
                f"B={case.batch} T={case.seq_len} D={case.d_model} "
                f"seed={case.seed} boundary={case.boundary} "
                "=====",
                flush=True,
            )
            run(
                [
                    args.python,
                    "-u",
                    "export_full_solve_fixture.py",
                    "--device",
                    "cpu",
                    "--batch-size",
                    str(case.batch),
                    "--seq-len",
                    str(case.seq_len),
                    "--d-model",
                    str(case.d_model),
                    "--seed",
                    str(case.seed),
                    "--boundary-mode",
                    case.boundary,
                    "--out-dir",
                    str(out),
                ],
                root,
            )
            run(
                [
                    "cargo",
                    "run",
                    "--quiet",
                    "--bin",
                    "full_solve",
                    "--",
                    str(Path("..") / out.relative_to(root)),
                    "--repeat",
                    str(args.repeat),
                ],
                root / "rust_runner",
            )
    finally:
        if not args.keep_fixtures:
            shutil.rmtree(fixtures, ignore_errors=True)
        if args.clean_target:
            shutil.rmtree(root / "rust_runner" / "target", ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
