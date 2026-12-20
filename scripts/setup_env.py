#!/usr/bin/env python3
"""Creates the project-local virtual environment and installs locked M1 deps."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements-m1.txt"


def venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def run(command: list[str]) -> None:
    print(" ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    if not VENV.exists():
        run([sys.executable, "-m", "venv", str(VENV)])
    python = venv_python()
    if not python.is_file():
        raise SystemExit(f"虚拟环境创建失败：{python}")
    run([str(python), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)])
    run([str(python), "-m", "pip", "check"])
    print(f"项目虚拟环境已就绪：{python}")
    print("之后用该解释器运行训练、评测和质量门。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
