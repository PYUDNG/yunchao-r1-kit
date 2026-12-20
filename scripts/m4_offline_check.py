#!/usr/bin/env python3
"""Run the headless Chromium/Edge file:// validation for an M4 single file."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--browser")
    args = parser.parse_args()
    node = shutil.which("node")
    if not node:
        raise SystemExit("未找到 node；无法运行离线浏览器校验")
    command = [node, str(ROOT / "scripts" / "m4_offline_check.mjs"), str(args.file.resolve())]
    if args.screenshot:
        command += ["--screenshot", str(args.screenshot.resolve())]
    if args.browser:
        command += ["--browser", args.browser]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
