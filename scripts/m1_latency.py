#!/usr/bin/env python3
"""Measure CPU model-analysis latency through the workbench path.

The measurement separates:

* the model scoring step (feature encoding, one forward over the current legal
  actions, masked probabilities and value), and
* one complete workbench ``/api/analyze`` request (engine enumeration, view
  state, model scoring and JSON response).

Scenarios cover 2/4/8 players in both a normal phase and a selection phase.
The script is intentionally read-only: it does not mutate checkpoints or game
state outside its own short-lived engine/server processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.engine import EngineClient  # noqa: E402
from ml.features import actors_for  # noqa: E402
from ml.paths import default_model_path  # noqa: E402

MODEL_ANALYSIS_LIMIT_MS = 100.0
WORKBENCH_REQUEST_LIMIT_MS = 1000.0
DEFAULT_CHECKPOINT = default_model_path()


def parse_players(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value < 2 or value > 8 for value in values):
        raise argparse.ArgumentTypeError("players 必须是 2~8 的逗号分隔列表")
    return values


def percentile(values: list[float], fraction: float) -> float:
    """Returns a deterministic nearest-rank percentile."""
    if not values:
        raise ValueError("没有测量值")
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return float(ordered[index])


def summarize(values: list[float]) -> dict[str, float | int]:
    return {
        "samples": len(values),
        "min_ms": float(min(values)),
        "median_ms": percentile(values, 0.5),
        "p95_ms": percentile(values, 0.95),
        "max_ms": float(max(values)),
    }


def _resident_bytes() -> int | None:
    """Returns the current process working set where the OS exposes it."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(ProcessMemoryCounters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            get_process_memory_info = psapi.GetProcessMemoryInfo
            get_process_memory_info.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            get_process_memory_info.restype = wintypes.BOOL
            process = kernel32.GetCurrentProcess()
            if get_process_memory_info(process, ctypes.byref(counters), counters.cb):
                return int(counters.WorkingSetSize)
        elif Path("/proc/self/statm").is_file():
            pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return None
    return None


def _state_for_phase(
    client: EngineClient,
    players: int,
    phase: str,
) -> tuple[str, dict[str, Any]]:
    steps = 3 if phase == "normal" else 7
    last_error = "没有生成可用的测量局面"
    for attempt in range(8):
        seed = f"m1-latency-{players}-{phase}-{attempt}"
        response = client.call(
            "new_game",
            players=players,
            event="none",
            initial_hp=150,
            select_order="random",
            score_mode="rank",
            seed=seed,
        )
        state = response["state"]
        view = response["view"]
        for _ in range(steps):
            if view.get("game_over"):
                break
            response = client.call(
                "auto_step",
                state=state,
                bots=["greedy"] * players,
            )
            state = response["state"]
            view = response["view"]
        if not view.get("game_over") and view.get("phase") == phase and actors_for(view):
            return state, view
        last_error = f"seed={seed} phase={view.get('phase')} game_over={view.get('game_over')}"
    raise RuntimeError(f"无法生成 {players} 人 {phase} 局面：{last_error}")


def build_scenarios(
    client: EngineClient,
    players_list: tuple[int, ...],
) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    for players in players_list:
        for phase in ("normal", "selection"):
            state, view = _state_for_phase(client, players, phase)
            player = actors_for(view)[0]
            analysis = client.call(
                "analyze",
                state=state,
                player=player,
                limit=180,
            )
            if not analysis.get("ok"):
                raise RuntimeError(f"引擎分析失败：{analysis.get('error')}")
            scenarios.append(
                {
                    "players": players,
                    "phase": phase,
                    "round": int(view.get("round", 0)),
                    "player": player,
                    "candidate_count": len(analysis["candidates"]),
                    "state": state,
                    "view": view,
                    "candidates": analysis["candidates"],
                }
            )
    return scenarios


def _post_analyze(url: str, scenario: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    payload = {
        "state": scenario["state"],
        "player": scenario["player"],
        "limit": 12,
        "analyzer": "model",
    }
    request = urllib.request.Request(
        url + "/api/analyze",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if not body.get("ok"):
        raise RuntimeError(f"工作台分析失败：{body.get('error')}")
    if body.get("analyzer") != "model":
        raise RuntimeError(f"工作台没有使用模型分析：{body.get('analyzer')}")
    return elapsed_ms, body


def measure_workbench_and_model(
    scenarios: list[dict[str, Any]],
    checkpoint: Path,
    *,
    warmups: int,
    samples: int,
    baseline_bytes: int | None,
) -> dict[str, Any]:
    from workbench.server import create_server

    server = create_server("127.0.0.1", 0, quiet=True, model_path=checkpoint)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
    )
    thread.start()
    after_load_bytes = _resident_bytes()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        analyzer = server.model_analyzer
        if analyzer is None:
            raise RuntimeError(server.model_error or "模型加载失败")
        health = None
        with urllib.request.urlopen(url + "/api/health", timeout=30) as response:
            health = json.loads(response.read().decode("utf-8"))
        if not health.get("model_available"):
            raise RuntimeError("工作台健康检查显示模型不可用")

        for scenario in scenarios:
            first_request_ms, body = _post_analyze(url, scenario)
            if body.get("model_name") != health.get("model_name"):
                raise RuntimeError("分析结果与健康检查的模型名称不一致")
            for _ in range(warmups):
                _post_analyze(url, scenario)
            request_times = []
            for _ in range(samples):
                request_ms, _ = _post_analyze(url, scenario)
                request_times.append(request_ms)
            scenario["workbench_request"] = {
                "first_ms": first_request_ms,
                **summarize(request_times),
            }

        for scenario in scenarios:
            for _ in range(warmups):
                analyzer.score(
                    scenario["view"],
                    scenario["player"],
                    scenario["candidates"],
                )
            model_times = []
            for _ in range(samples):
                started = time.perf_counter()
                analyzer.score(
                    scenario["view"],
                    scenario["player"],
                    scenario["candidates"],
                )
                model_times.append((time.perf_counter() - started) * 1000.0)
            scenario["model_analysis"] = summarize(model_times)

        import torch

        environment = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
        }
        metadata = dict(server.model_metadata or {})
        config = server.model_analyzer.model.config
        model = {
            "name": metadata.get("name"),
            "iteration": metadata.get("iteration"),
            "feature_version": metadata.get(
                "feature_version", getattr(config, "feature_version", None)
            ),
            "input_dim": config.input_dim,
            "action_dim": config.action_dim,
            "action_feature_dim": config.action_feature_dim,
            "hidden_dim": config.hidden_dim,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    memory = {
        "baseline_bytes": baseline_bytes,
        "after_model_load_bytes": after_load_bytes,
        "checkpoint_bytes": checkpoint.stat().st_size,
    }
    return {
        "health": health,
        "environment": environment,
        "model": model,
        "memory": memory,
    }


def _gate_failures(scenarios: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    for scenario in scenarios:
        label = f"{scenario['players']}p {scenario['phase']}"
        model_p95 = float(scenario["model_analysis"]["p95_ms"])
        request_p95 = float(scenario["workbench_request"]["p95_ms"])
        if model_p95 > MODEL_ANALYSIS_LIMIT_MS:
            failures.append(
                f"{label}: model p95 {model_p95:.2f} ms > {MODEL_ANALYSIS_LIMIT_MS:.0f} ms"
            )
        if request_p95 > WORKBENCH_REQUEST_LIMIT_MS:
            failures.append(
                f"{label}: request p95 {request_p95:.2f} ms > "
                f"{WORKBENCH_REQUEST_LIMIT_MS:.0f} ms"
            )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU 模型分析时延测量")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--players", type=parse_players, default=(2, 4, 8))
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    if args.warmups < 0 or args.samples < 1:
        parser.error("warmups 必须为非负整数、samples 必须为正整数")
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        print(f"未找到检查点：{checkpoint}", file=sys.stderr)
        return 2

    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    client = EngineClient()
    try:
        scenarios = build_scenarios(client, args.players)
    finally:
        client.close()

    baseline_bytes = _resident_bytes()
    measurement = measure_workbench_and_model(
        scenarios,
        checkpoint,
        warmups=args.warmups,
        samples=args.samples,
        baseline_bytes=baseline_bytes,
    )
    failures = _gate_failures(scenarios)
    result = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "model": measurement["model"],
        "health": measurement["health"],
        "environment": measurement["environment"],
        "memory": measurement["memory"],
        "limits_ms": {
            "model_analysis": MODEL_ANALYSIS_LIMIT_MS,
            "workbench_request": WORKBENCH_REQUEST_LIMIT_MS,
        },
        "gate_basis": "warm p95",
        "scenarios": [
            {
                "players": scenario["players"],
                "phase": scenario["phase"],
                "round": scenario["round"],
                "player": scenario["player"],
                "candidate_count": scenario["candidate_count"],
                "model_analysis": scenario["model_analysis"],
                "workbench_request": scenario["workbench_request"],
            }
            for scenario in scenarios
        ],
        "gate": {
            "passed": not failures,
            "failures": failures,
        },
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    environment = measurement["environment"]
    print(
        f"checkpoint={checkpoint} name={measurement['model']['name']} "
        f"iteration={measurement['model']['iteration']} "
        f"feature_version={measurement['model']['feature_version']} "
        f"sha256={digest}"
    )
    print(
        f"python={environment['python']} torch={environment['torch_version']} "
        f"cpu={environment['processor']} logical_cpus={environment['logical_cpus']} "
        f"torch_threads={environment['torch_threads']} samples={args.samples}"
    )
    working_set = measurement["memory"]["after_model_load_bytes"]
    if working_set is not None:
        print(f"process working set after model load: {working_set / (1024 * 1024):.1f} MiB")
    print(
        f"{'players':>7} {'phase':>9} {'cand':>5} {'model_med':>10} "
        f"{'model_p95':>10} {'request_first':>13} {'request_p95':>11}"
    )
    for scenario in scenarios:
        model_analysis = scenario["model_analysis"]
        request = scenario["workbench_request"]
        print(
            f"{scenario['players']:7d} {scenario['phase']:>9} "
            f"{scenario['candidate_count']:5d} "
            f"{model_analysis['median_ms']:10.2f} {model_analysis['p95_ms']:10.2f} "
            f"{request['first_ms']:13.2f} {request['p95_ms']:11.2f}"
        )
    if args.gate:
        if failures:
            print("CPU model latency gate failed:", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            return 1
        print("CPU model latency gate passed (warm p95)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
