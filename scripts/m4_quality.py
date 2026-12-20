#!/usr/bin/env python3
"""Run the full M4 gate: project quality gate plus the offline single-file build checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print(f"\n$ {' '.join(command)}")
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    run([sys.executable, "scripts/quality.py"])
    run([sys.executable, "scripts/m4_build.py", "--wasm", "--offline-check"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
