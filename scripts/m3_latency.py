#!/usr/bin/env python3
"""Measure M3 search latency through the workbench request path.

Scenarios are chosen so that search has at least two policy-plausible
candidates; otherwise the search would often fall back immediately and the
measurement would not exercise the budget.  Every budget tier is measured
against the same checkpoint and scenario set.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.analysis import ModelAnalyzer  # noqa: E402
from ml.engine import EngineClient  # noqa: E402
from ml.features import action_count, action_from_index, actors_for  # noqa: E402
from ml.paths import default_model_path  # noqa: E402
from ml.search import (  # noqa: E402
    DEFAULT_CANDIDATES_BY_PHASE,
    SEARCH_BUDGETS_MS,
    SearchConfig,
)
from ml.search_eval import _direct_action  # noqa: E402


def parse_players(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value < 2 or value > 8 for value in values):
        raise argparse.ArgumentTypeError("players 必须是 2~8 的逗号分隔列表")
    return values


def parse_phases(text: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in text.split(",") if part.strip())
    allowed = {"normal", "selection"}
    if not values or any(value not in allowed for value in values):
        raise argparse.ArgumentTypeError("phases 必须是 normal,selection 的列表")
    return values


def parse_budgets(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values or any(value not in SEARCH_BUDGETS_MS for value in values):
        raise argparse.ArgumentTypeError(
            f"budgets 必须是 {SEARCH_BUDGETS_MS} 的子集"
        )
    return values


def percentile(values: list[float], fraction: float) -> float:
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


def _plausible_count(
    view: dict[str, Any],
    candidates: list[dict[str, Any]],
    probabilities: np.ndarray,
    phase: str,
) -> int:
    config = SearchConfig()
    limit = config.max_candidates
    if limit is None:
        limit = DEFAULT_CANDIDATES_BY_PHASE.get(phase, 8)
    count_limit = action_count(view)
    ordered = sorted(
        candidates,
        key=lambda item: (
            -float(
                probabilities[
                    (int(item.get("card_id", 0)) - 1) * 20 + int(item["position"])
                    if phase == "selection"
                    else int(item["position"])
                ]
            ),
            int(item["position"]),
        ),
    )
    if not ordered:
        return 0
    def index_of(item: dict[str, Any]) -> int:
        return (
            (int(item.get("card_id", 0)) - 1) * 20 + int(item["position"])
            if phase == "selection"
            else int(item["position"])
        )

    top_index = index_of(ordered[0])
    top_probability = float(probabilities[top_index]) if top_index < count_limit else 0.0
    threshold = max(
        float(config.min_probability),
        top_probability * float(config.min_relative_probability),
    )
    selected = 1
    for item in ordered[1:]:
        if selected >= limit:
            break
        index = index_of(item)
        if index < count_limit and probabilities[index] >= threshold:
            selected += 1
    return selected


def find_effective_scenario(
    client: EngineClient,
    analyzer: ModelAnalyzer,
    *,
    players: int,
    phase: str,
    max_games: int = 12,
) -> dict[str, Any]:
    """Finds a direct-model game state where search has at least two candidates."""
    last_error = "没有找到合适局面"
    for game_index in range(max_games):
        seed = f"m3-latency-{players}-{phase}-{game_index}"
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
        steps = 0
        while not view.get("game_over") and steps < 5000:
            actors = actors_for(view)
            if view["phase"] == "selection":
                actor = int(view["selection_current"])
                analysis = client.call(
                    "analyze", state=state, player=actor, limit=180
                )
                candidates = list(analysis.get("candidates", []))
                probabilities, _ = analyzer.score(view, actor, candidates)
                count = _plausible_count(view, candidates, probabilities, "selection")
                if phase == "selection" and count >= 2:
                    return {
                        "seed": seed,
                        "state": state,
                        "view": view,
                        "player": actor,
                        "plausible_candidates": count,
                    }
                action = _direct_action(analyzer, view, actor, candidates)
                response = client.call("step", state=state, actions=[action])
            else:
                analysis = client.call("analyze_all", state=state)
                by_player = {
                    int(item["player"]): list(item.get("candidates", []))
                    for item in analysis.get("results", [])
                }
                best: tuple[int, int] | None = None
                for actor in actors:
                    candidates = by_player.get(actor)
                    if not candidates:
                        continue
                    probabilities, _ = analyzer.score(view, actor, candidates)
                    count = _plausible_count(
                        view, candidates, probabilities, view["phase"]
                    )
                    if best is None or count > best[0]:
                        best = (count, actor)
                if phase == view["phase"] and best is not None and best[0] >= 2:
                    return {
                        "seed": seed,
                        "state": state,
                        "view": view,
                        "player": int(best[1]),
                        "plausible_candidates": int(best[0]),
                    }
                actions = []
                for actor in actors:
                    candidates = by_player.get(actor)
                    if candidates is None:
                        raise RuntimeError("引擎没有返回候选行动")
                    actions.append(
                        _direct_action(analyzer, view, actor, candidates)
                    )
                response = client.call("step", state=state, actions=actions)
            state = response["state"]
            view = response["view"]
            steps += 1
        last_error = (
            f"seed={seed} phase={view.get('phase')} game_over={view.get('game_over')}"
        )
    raise RuntimeError(f"无法找到 {players} 人 {phase} 搜索局面：{last_error}")


def _post_analyze(url: str, payload: dict[str, Any], timeout: float) -> tuple[float, dict]:
    request = urllib.request.Request(
        url + "/api/analyze",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return (time.perf_counter() - started) * 1000.0, body


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 搜索时延与内存测量")
    parser.add_argument("--checkpoint", type=Path, default=default_model_path())
    parser.add_argument("--players", type=parse_players, default=(2, 4, 8))
    parser.add_argument("--phases", type=parse_phases, default=("normal", "selection"))
    parser.add_argument("--budgets", type=parse_budgets, default=(1000, 3000, 5000, 30000))
    parser.add_argument("--samples-per-tier", type=int, default=1)
    parser.add_argument("--max-games", type=int, default=12)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    if args.samples_per_tier < 1:
        parser.error("samples-per-tier 必须为正整数")
    if args.quick:
        args.players = (4,)
        args.phases = ("normal",)
        args.budgets = (1000,)
        args.samples_per_tier = 1
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        print(f"未找到检查点：{checkpoint}", file=sys.stderr)
        return 2
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    baseline_bytes = _resident_bytes()
    client = EngineClient()
    try:
        analyzer = ModelAnalyzer(checkpoint)
        scenarios = [
            find_effective_scenario(
                client,
                analyzer,
                players=players,
                phase=phase,
                max_games=args.max_games,
            )
            for players in args.players
            for phase in args.phases
        ]
    finally:
        client.close()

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
    results: list[dict[str, Any]] = []
    try:
        health = None
        with urllib.request.urlopen(url + "/api/health", timeout=30) as response:
            health = json.loads(response.read().decode("utf-8"))
        for scenario in scenarios:
            direct_payload = {
                "state": scenario["state"],
                "player": scenario["player"],
                "limit": 8,
                "analyzer": "model",
            }
            direct_ms, direct_body = _post_analyze(url, direct_payload, 30)
            budgets = []
            for budget in args.budgets:
                times = []
                last_body: dict[str, Any] = {}
                for _ in range(args.samples_per_tier):
                    payload = {
                        "state": scenario["state"],
                        "player": scenario["player"],
                        "limit": 8,
                        "analyzer": "search",
                        "budget_ms": budget,
                    }
                    elapsed_ms, body = _post_analyze(
                        url,
                        payload,
                        timeout=max(60.0, budget / 1000.0 * 4 + 30),
                    )
                    if not body.get("ok"):
                        raise RuntimeError(
                            f"搜索请求失败：{body.get('error')}"
                        )
                    times.append(elapsed_ms)
                    last_body = body
                budgets.append(
                    {
                        "budget_ms": budget,
                        "request": summarize(times),
                        "elapsed_ms": last_body.get("search", {}).get("elapsed_ms"),
                        "samples": last_body.get("search", {}).get("samples"),
                        "fallback": bool(last_body.get("search", {}).get("fallback")),
                        "fallback_reason": last_body.get("search", {}).get("fallback_reason"),
                        "candidates_evaluated": last_body.get("search", {}).get(
                            "candidates_evaluated"
                        ),
                        "recommendation_changed": bool(
                            last_body.get("recommendation_changed")
                        ),
                        "analyzer": last_body.get("analyzer"),
                    }
                )
            results.append(
                {
                    "players": scenario["players"] if "players" in scenario else None,
                    "phase": scenario["view"]["phase"],
                    "seed": scenario["seed"],
                    "player": scenario["player"],
                    "round": scenario["view"]["round"],
                    "plausible_candidates": scenario["plausible_candidates"],
                    "direct_request": {
                        "request_ms": direct_ms,
                        "analyzer": direct_body.get("analyzer"),
                    },
                    "budgets": budgets,
                }
            )
        after_search_bytes = _resident_bytes()
        import torch

        environment = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        }
        metadata = dict(server.model_metadata or {})
        config = server.model_analyzer.model.config
        model = {
            "name": metadata.get("name"),
            "iteration": metadata.get("iteration"),
            "feature_version": metadata.get(
                "feature_version", config.feature_version
            ),
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    failures: list[str] = []
    for scenario, result in zip(scenarios, results):
        result["players"] = scenario["view"]["options"]["players"]
        label = f"{result['players']}p {result['phase']}"
        any_effective = False
        for tier in result["budgets"]:
            limit = tier["budget_ms"] + max(500.0, 0.05 * tier["budget_ms"])
            if tier["request"]["p95_ms"] > limit:
                failures.append(
                    f"{label} {tier['budget_ms']}ms: p95 "
                    f"{tier['request']['p95_ms']:.0f} ms > {limit:.0f} ms"
                )
            if tier["fallback"]:
                reason = str(tier.get("fallback_reason") or "")
                budget_fallback = reason.startswith("预算内未完成")
                if not budget_fallback:
                    failures.append(
                        f"{label} {tier['budget_ms']}ms: unexpected search fallback "
                        f"({reason})"
                    )
            else:
                any_effective = True
        if not any_effective:
            failures.append(
                f"{label}: no budget tier produced a complete search sample"
            )
    memory = {
        "baseline_bytes": baseline_bytes,
        "after_model_load_bytes": after_load_bytes,
        "after_search_bytes": after_search_bytes,
    }
    if (
        after_load_bytes is not None
        and after_search_bytes is not None
        and after_search_bytes - after_load_bytes > 256 * 1024 * 1024
    ):
        failures.append(
            f"search memory growth > 256 MiB: "
            f"{(after_search_bytes - after_load_bytes) / (1024 * 1024):.1f} MiB"
        )

    result = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "health": health,
        "model": model,
        "environment": environment,
        "memory": memory,
        "budgets_ms": list(args.budgets),
        "samples_per_tier": args.samples_per_tier,
        "scenarios": results,
        "gate": {"passed": not failures, "failures": failures},
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        f"checkpoint={checkpoint} model={model['name']} iteration={model['iteration']} "
        f"sha256={digest}"
    )
    if after_search_bytes is not None:
        print(
            f"working set after search: {after_search_bytes / (1024 * 1024):.1f} MiB "
            f"(after load {after_load_bytes / (1024 * 1024):.1f} MiB)"
        )
    for item in results:
        print(
            f"{item['players']}p {item['phase']} round={item['round']} "
            f"player={item['player']} plausible={item['plausible_candidates']}"
        )
        for tier in item["budgets"]:
            print(
                f"  budget={tier['budget_ms']:5d}ms "
                f"request={tier['request']['median_ms']:8.1f}ms "
                f"p95={tier['request']['p95_ms']:8.1f}ms "
                f"search={tier['elapsed_ms']}ms samples={tier['samples']} "
                f"fallback={tier['fallback']}"
            )
    if args.gate:
        if failures:
            print("M3 search latency gate failed:", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            return 1
        print("M3 search latency gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
