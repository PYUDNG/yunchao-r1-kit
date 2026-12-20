#!/usr/bin/env python3
"""Project quality gate.

Runs the compiler build (warnings are errors), C++ rule tests, Python/HTTP
tests, source hygiene checks, UI JavaScript syntax check, a short engine
throughput benchmark, and CPU model-analysis latency when a checkpoint is
available. Exits non-zero on the first failed gate.

The engine throughput thresholds are intentionally modest; model-analysis
latency limits are defined by ADR-017.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
CLI = BUILD / ("cloudcomb_cli.exe" if os.name == "nt" else "cloudcomb_cli")
TESTS = BUILD / ("cloudcomb_tests.exe" if os.name == "nt" else "cloudcomb_tests")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.paths import default_model_path  # noqa: E402

SKIP_DIRS = {
    "third_party",
    "build",
    ".git",
    ".venv",
    "venv",
    ".playwright-mcp",
    "__pycache__",
    "checkpoints",
    "runs",
    "data",
    "node_modules",
    "dist",
    "generated",
}
SOURCE_SUFFIXES = {
    ".cpp",
    ".hpp",
    ".py",
    ".js",
    ".mjs",
    ".css",
    ".html",
    ".svg",
    ".md",
    ".txt",
    ".ts",
    ".vue",
}
TEXT_NAMES = {".gitignore", "LICENSE", "README"}


def run(label: str, command: list[str], cwd: Path = ROOT) -> None:
    print(f"\n== {label} ==")
    print("$ " + " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def style_scan() -> list[str]:
    problems: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in SOURCE_SUFFIXES and path.name not in TEXT_NAMES:
            continue
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(ROOT)
        for line_number, line in enumerate(text.splitlines(), 1):
            if line.rstrip() != line:
                problems.append(f"{relative}:{line_number}: trailing whitespace")
            if "\t" in line:
                problems.append(f"{relative}:{line_number}: tab character")
        if text and not text.endswith("\n"):
            problems.append(f"{relative}: missing final newline")
    return problems


def benchmark() -> None:
    print("\n== engine throughput ==")
    thresholds = [
        ("4p greedy", 4, 50.0),
        ("8p greedy", 8, 100.0),
    ]
    for label, players, limit_ms in thresholds:
        request = {
            "players": players,
            "event": "random",
            "seed": "",
            "initial_hp": 150,
            "select_order": "random",
            "score_mode": "rank",
            "bots": ["greedy"] * players,
            "repeat": 50,
            "max_steps": 5000,
        }
        started = time.perf_counter()
        completed = subprocess.run(
            [str(CLI), "simulate"],
            input=json.dumps(request, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=ROOT,
            check=True,
        )
        wall_ms = (time.perf_counter() - started) * 1000
        response = json.loads(completed.stdout)
        if not response.get("ok"):
            raise SystemExit(f"{label} benchmark failed: {response.get('error')}")
        average = float(response["average_ms"])
        print(f"{label}: average {average:.3f} ms/game (wall {wall_ms:.1f} ms for {response['games']} games)")
        if average > limit_ms:
            raise SystemExit(f"{label} exceeded M0 throughput gate ({average:.3f} ms > {limit_ms} ms)")


def model_latency() -> None:
    print("\n== CPU model analysis latency ==")
    configured = os.environ.get("YUNCHAO_MODEL_PATH")
    if configured:
        checkpoint = Path(configured)
    else:
        checkpoint = default_model_path()
    if not checkpoint.is_file():
        print(f"SKIP: checkpoint not found: {checkpoint}")
        return
    run(
        "CPU model analysis latency",
        [
            sys.executable,
            "scripts/m1_latency.py",
            "--checkpoint",
            str(checkpoint),
            "--gate",
        ],
    )


def search_latency() -> None:
    print("\n== M3 search latency smoke ==")
    configured = os.environ.get("YUNCHAO_MODEL_PATH")
    if configured:
        checkpoint = Path(configured)
    else:
        checkpoint = default_model_path()
    if not checkpoint.is_file():
        print(f"SKIP: checkpoint not found: {checkpoint}")
        return
    run(
        "M3 search latency smoke (4p normal, 1s budget)",
        [
            sys.executable,
            "scripts/m3_latency.py",
            "--checkpoint",
            str(checkpoint),
            "--quick",
            "--gate",
        ],
    )


def m4_frontend() -> None:
    print("\n== M4 frontend typecheck and tests ==")
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        print("SKIP: npm not found")
        return
    web = ROOT / "web"
    if not (web / "node_modules").is_dir() or not (
        web / "src" / "generated" / "engine.js"
    ).is_file():
        print("SKIP: run scripts/m4_build.py to prepare the M4 frontend assets")
        return
    run("M4 frontend typecheck", [npm, "run", "typecheck"], cwd=web)
    run("M4 frontend tests", [npm, "test"], cwd=web)


def main() -> int:
    print("云巢AI 质量门")
    try:
        import torch  # noqa: F401
    except ImportError as error:
        raise SystemExit(
            "质量门需要项目虚拟环境中的 PyTorch；请用 "
            r".venv\Scripts\python.exe scripts/quality.py（POSIX 为 .venv/bin/python）运行。"
        ) from error
    run("build (warnings as errors)", [sys.executable, "scripts/build.py"])
    run("C++ rule tests", [str(TESTS)])

    print("\n== source hygiene ==")
    problems = style_scan()
    if problems:
        print("\n".join(problems[:100]))
        raise SystemExit(f"source hygiene failed ({len(problems)} problems)")
    print("OK: no trailing whitespace/tabs; all files end with newline")

    print("\n== Python tests ==")
    run("Python/CLI/workbench tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])

    print("\n== Python syntax ==")
    run(
        "compileall",
        [sys.executable, "-m", "compileall", "-q", "workbench", "ml", "scripts", "tests"],
    )

    node = shutil.which("node")
    if node:
        run("JavaScript syntax", [node, "--check", "workbench/static/app.js"])
        run("M4 offline check syntax", [node, "--check", "scripts/m4_offline_check.mjs"])
    else:
        print("\n== JavaScript syntax ==\nSKIP: node not found")

    m4_frontend()
    benchmark()
    model_latency()
    search_latency()
    print("\nQUALITY GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
