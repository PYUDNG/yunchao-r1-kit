#!/usr/bin/env python3
"""Build the M0 rule engine binaries with a C++17 compiler.

The project currently targets MinGW g++ on Windows and g++/clang++ on POSIX.
CMake/MSVC packaging can be added later; the build contract here is simply
"a C++17 compiler and python". Run from any directory:

    python scripts/build.py
    python scripts/build.py --clean
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
INCLUDE = ROOT / "engine" / "include"
THIRD_PARTY = ROOT / "third_party"

CORE_SOURCES = [
    "engine/src/card.cpp",
    "engine/src/board.cpp",
    "engine/src/game.cpp",
    "engine/src/game_json.cpp",
    "engine/src/bot.cpp",
    "engine/src/api.cpp",
    "engine/src/visible.cpp",
    "engine/src/visible_api.cpp",
]
CLI_SOURCES = CORE_SOURCES + ["engine/src/main.cpp"]
TEST_SOURCES = [
    "engine/src/card.cpp",
    "engine/src/board.cpp",
    "engine/src/game.cpp",
    "engine/src/game_json.cpp",
    "engine/src/bot.cpp",
    "engine/src/visible.cpp",
    "engine/tests/test_main.cpp",
]


def compiler() -> str:
    cxx = os.environ.get("CXX")
    if cxx:
        return cxx
    for candidate in ("g++", "clang++"):
        if shutil.which(candidate):
            return candidate
    raise SystemExit("未找到 C++ 编译器；请安装 g++/clang++ 或设置 CXX 环境变量")


def exe(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return BUILD / (name + suffix)


def run(command: list[str]) -> None:
    print(" ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def build() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    cxx = compiler()
    common = [
        cxx,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        f"-I{INCLUDE}",
        "-isystem",
        str(THIRD_PARTY),
    ]
    run(common + [str(ROOT / source) for source in CLI_SOURCES] + ["-o", str(exe("cloudcomb_cli"))])
    run(common + [str(ROOT / source) for source in TEST_SOURCES] + ["-o", str(exe("cloudcomb_tests"))])


def clean() -> None:
    if BUILD.exists():
        shutil.rmtree(BUILD)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", action="store_true", help="remove build/ first")
    args = parser.parse_args()
    if args.clean:
        clean()
    build()
    print(f"built {exe('cloudcomb_cli')}")
    print(f"built {exe('cloudcomb_tests')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
