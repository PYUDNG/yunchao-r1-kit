#!/usr/bin/env python3
"""Build and verify the M4 offline single-file browser deliverable."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
GENERATED = WEB / "src" / "generated"
OUT = ROOT / "build" / "m4" / "yunchao-m4.html"


def run(label: str, command: list[str], cwd: Path = ROOT) -> None:
    print(f"\n== {label} ==")
    print("$ " + " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def resolve_npm() -> str:
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        raise SystemExit("未找到 npm；请安装 Node.js 和 npm")
    return npm


def ensure_assets(force_wasm: bool) -> None:
    run("M4 model export", [sys.executable, "scripts/m4_model_export.py"])
    GENERATED.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        WEB / "wasm" / "engine.d.ts",
        GENERATED / "engine.d.ts",
    )
    if not force_wasm and (GENERATED / "engine.js").is_file():
        print("\n== WASM engine ==\nusing existing web/src/generated/engine.js")
        return
    wsl = shutil.which("wsl")
    if os.name == "nt" and wsl:
        run("WASM engine (WSL Emscripten)", [wsl, "bash", "web/wasm/build_engine.sh"])
    else:
        run("WASM engine", ["bash", "web/wasm/build_engine.sh"])
    if not (GENERATED / "engine.js").is_file():
        raise SystemExit("WASM 构建完成，但没有找到 web/src/generated/engine.js")


def ensure_node_dependencies(npm: str) -> None:
    if (WEB / "node_modules").is_dir():
        return
    if (WEB / "package-lock.json").is_file():
        run("npm ci", [npm, "ci", "--no-audit", "--no-fund"], cwd=WEB)
    else:
        run("npm install", [npm, "install", "--no-audit", "--no-fund"], cwd=WEB)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wasm", action="store_true", help="always rebuild the WASM engine")
    parser.add_argument("--skip-test", action="store_true", help="skip typecheck and unit tests")
    parser.add_argument("--offline-check", action="store_true", help="also run headless file:// check")
    parser.add_argument("--screenshot", type=Path, help="save an offline-check screenshot")
    args = parser.parse_args()

    ensure_assets(args.wasm)
    npm = resolve_npm()
    ensure_node_dependencies(npm)
    if not args.skip_test:
        run("M4 frontend typecheck", [npm, "run", "typecheck"], cwd=WEB)
        run("M4 frontend tests", [npm, "test"], cwd=WEB)
    run("M4 single-file build", [npm, "run", "build"], cwd=WEB)
    source = WEB / "dist" / "index.html"
    if not source.is_file():
        raise SystemExit("Vite 没有生成 web/dist/index.html")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, OUT)
    print(f"\nwrote {OUT} ({OUT.stat().st_size} bytes)")
    if args.offline_check:
        command = [sys.executable, "scripts/m4_offline_check.py", str(OUT)]
        if args.screenshot:
            command += ["--screenshot", str(args.screenshot)]
        run("M4 offline file:// check", command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
