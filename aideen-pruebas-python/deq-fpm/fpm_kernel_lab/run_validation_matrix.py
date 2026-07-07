from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run FPM memory-scan fixture validation matrix.")
    parser.add_argument("--python", default=str(root / ".." / ".venv" / "bin" / "python"))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--keep-fixtures", action="store_true")
    args = parser.parse_args()

    cases = [(1, 1, 7), (2, 16, 32), (1, 16, 65), (8, 128, 128)]
    boundaries = ["random", "zero"]
    fixtures = root / "fixtures" / "validation_matrix"
    shutil.rmtree(fixtures, ignore_errors=True)

    try:
        for b, t, d in cases:
            for boundary in boundaries:
                out = fixtures / f"b{b}_t{t}_d{d}_{boundary}"
                print(f"===== B={b} T={t} D={d} boundary={boundary} =====", flush=True)
                run([
                    args.python,
                    "-u",
                    "export_fixture.py",
                    "--device",
                    "cpu",
                    "--batch-size",
                    str(b),
                    "--seq-len",
                    str(t),
                    "--d-model",
                    str(d),
                    "--seed",
                    "0",
                    "--boundary-mode",
                    boundary,
                    "--out-dir",
                    str(out),
                ], root)
                run([args.python, "-u", "validate_fixture.py", str(out)], root)
                run([
                    "cargo",
                    "run",
                    "--quiet",
                    "--",
                    str(Path("..") / out.relative_to(root)),
                    "both",
                    "--repeat",
                    str(args.repeat),
                ], root / "rust_runner")
    finally:
        if not args.keep_fixtures:
            shutil.rmtree(root / "fixtures", ignore_errors=True)
            shutil.rmtree(root / "rust_runner" / "target", ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
