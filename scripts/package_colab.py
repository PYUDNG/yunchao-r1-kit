#!/usr/bin/env python3
"""Creates a Git-archive Colab package with an explicit commit marker."""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_output(*arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=30,
    )
    return completed.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="生成带提交标记的云端代码包")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "dist" / "yunchao-colab.zip",
        help="输出 zip 路径",
    )
    parser.add_argument("--ref", default="HEAD", help="要打包的 Git 引用")
    args = parser.parse_args()

    commit = git_output("rev-parse", args.ref)
    dirty = bool(git_output("status", "--porcelain"))
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            f"--output={output}",
            args.ref,
        ],
        cwd=ROOT,
        check=True,
        timeout=120,
    )
    with zipfile.ZipFile(output, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(".git_commit", commit + "\n")
        archive.writestr(".git_dirty", "true\n" if dirty else "false\n")
    print(f"packaged {args.ref} @ {commit} dirty={dirty} -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
