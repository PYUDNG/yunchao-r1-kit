"""Read-only heterogeneous stress test for frozen coevolution snapshots.

This module never updates a model.  It plays deterministic games with a
temporary focal seat and one of several frozen external opponents, then pairs
each candidate game with a baseline game generated from the same environment
seed and seat/composition plan.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .duel import _select_actions
from .engine import EngineClient
from .games import ALL_EVENTS, event_label
from .mixed_league import mixed_seat_assignment
from .model import load_model

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_KIND = "r1-coevolution-p1a-stress-v1"
PROTOCOL_KINDS = {
    PROTOCOL_KIND,
    "r1-coevolution-p2a-confirm-v1",
    "r1-coevolution-qd-pilot-v1",
    "r1-coevolution-qd-archive-v2",
    "r1-coevolution-generation-trace-v1",
    "r1-coevolution-budget-pilot-v1",
    "r1-coevolution-gae-pilot-v1",
    "r1-action-scoring-pilot-v1",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_rng(text: str) -> np.random.Generator:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _model_path(entry: dict[str, Any]) -> Path:
    path = Path(entry["path"])
    return path if path.is_absolute() else ROOT / path


def _model_entries(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    entries = [protocol["baseline"], *protocol["candidates"], *protocol["opponents"]]
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        model_id = str(entry["id"])
        if model_id in result:
            raise ValueError(f"模型 id 重复：{model_id}")
        if len(str(entry["sha256"])) != 64:
            raise ValueError(f"模型 SHA-256 格式错误：{model_id}")
        result[model_id] = entry
    return result


def load_protocol(path: Path | str) -> dict[str, Any]:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    if protocol.get("protocol") not in PROTOCOL_KINDS:
        raise ValueError("不是已预登记的异质压力/确认评测协议")
    baseline = protocol["baseline"]
    candidates = protocol["candidates"]
    opponents = protocol["opponents"]
    if not candidates or not opponents:
        raise ValueError("必须至少有一个候选和外部对手")
    ids = [baseline["id"], *(row["id"] for row in candidates), *(row["id"] for row in opponents)]
    if len(ids) != len(set(ids)):
        raise ValueError("模型 id 必须唯一")
    if "default" in ids[1:]:
        raise ValueError("默认模型只能作为基线")
    for mode in ("duel", "mixed"):
        config = protocol[mode]
        if tuple(config["events"]) != ALL_EVENTS:
            raise ValueError(f"{mode} 必须覆盖按固定顺序排列的九类事件")
    if int(protocol["duel"]["players"]) != 2:
        raise ValueError("duel 固定为两人局")
    if list(protocol["mixed"]["players"]) != list(range(3, 9)):
        raise ValueError("mixed 固定为三至八人局")
    if int(protocol["duel"]["games_per_event"]) < 1 or int(protocol["mixed"]["games_per_cell"]) < 1:
        raise ValueError("每层对局数必须为正")
    _model_entries(protocol)
    return protocol


def expected_task_count(protocol: dict[str, Any]) -> int:
    targets = 1 + len(protocol["candidates"])
    return targets * len(protocol["opponents"]) + targets * len(protocol["mixed"]["players"])


def task_specs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    targets = [protocol["baseline"], *protocol["candidates"]]
    specs: list[dict[str, Any]] = []
    for target in targets:
        for opponent in protocol["opponents"]:
            specs.append(
                {
                    "id": f"duel__{target['id']}__{opponent['id']}",
                    "mode": "duel",
                    "target_id": target["id"],
                    "opponent_id": opponent["id"],
                }
            )
        for players in protocol["mixed"]["players"]:
            specs.append(
                {
                    "id": f"mixed__{target['id']}__p{players}",
                    "mode": "mixed",
                    "target_id": target["id"],
                    "players": int(players),
                }
            )
    if len(specs) != expected_task_count(protocol):
        raise AssertionError("任务数与协议不一致")
    if len({row["id"] for row in specs}) != len(specs):
        raise AssertionError("任务 id 不唯一")
    return specs


def task_path(out_dir: Path, task_id: str) -> Path:
    return out_dir / "tasks" / f"{task_id}.json"


def _games_per_task(protocol: dict[str, Any], spec: dict[str, Any]) -> int:
    if spec["mode"] == "duel":
        return len(protocol["duel"]["events"]) * int(protocol["duel"]["games_per_event"])
    return len(protocol["mixed"]["events"]) * int(protocol["mixed"]["games_per_cell"])


def _load_and_check_models(
    entries: list[dict[str, Any]], *, threads: int
) -> tuple[dict[str, Any], dict[str, str]]:
    if threads > 0:
        torch.set_num_threads(threads)
    models: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for entry in entries:
        path = _model_path(entry)
        actual = _sha256(path)
        if actual != entry["sha256"]:
            raise ValueError(f"模型哈希与冻结协议不一致：{entry['id']} {actual}")
        model, _ = load_model(path)
        if model.config.feature_version != 5 or model.config.input_dim != 2365:
            raise ValueError(f"模型不是预登记的 v5/2365：{entry['id']}")
        models[str(entry["id"])] = model.to("cpu").eval()
        hashes[str(entry["id"])] = actual
    return models, hashes


def play_model_table(
    client: EngineClient,
    models: dict[str, Any],
    seat_model_ids: list[str],
    *,
    target_id: str,
    seed: str,
    event: str,
    max_steps: int = 5000,
) -> dict[str, Any]:
    """Plays one game with a possibly different checkpoint at every seat."""
    if target_id not in seat_model_ids:
        raise ValueError("每个受测局面必须恰有一个目标座位")
    if seat_model_ids.count(target_id) != 1:
        raise ValueError("每个受测局面必须恰有一个目标座位")
    for model_id in seat_model_ids:
        if model_id not in models:
            raise ValueError(f"座位使用了未加载模型：{model_id}")

    response = client.call(
        "new_game",
        players=len(seat_model_ids),
        event=event,
        initial_hp=150,
        select_order="random",
        score_mode="rank",
        seed=seed,
    )
    state = response["state"]
    view = response["view"]
    devices = {
        model_id: next(model.parameters()).device for model_id, model in models.items()
    }
    target_seat = seat_model_ids.index(target_id)
    steps = 0
    with torch.no_grad():
        while not view["game_over"]:
            if steps >= max_steps:
                raise RuntimeError(f"异质压力测试对局超过最大步数 {max_steps}")
            actors = [int(actor) for actor in _active_actors(view)]
            if not actors:
                raise RuntimeError(f"阶段 {view['phase']} 没有可行动玩家")
            analysis = client.call("analyze_all", state=state)
            analysis_by_player = {
                int(result["player"]): result["candidates"]
                for result in analysis["results"]
            }
            actions_by_player: dict[int, dict[str, int]] = {}
            for model_id in dict.fromkeys(seat_model_ids[actor] for actor in actors):
                group = [actor for actor in actors if seat_model_ids[actor] == model_id]
                actions_by_player.update(
                    _select_actions(
                        models[model_id],
                        view,
                        group,
                        analysis_by_player,
                        device=devices[model_id],
                    )
                )
            response = client.call(
                "step",
                state=state,
                actions=[actions_by_player[actor] for actor in actors],
            )
            state = response["state"]
            view = response["view"]
            steps += 1
    players = view["players"]
    if len(players) != len(seat_model_ids):
        raise RuntimeError("引擎返回的人数与座位数不一致")
    rank_scores = [int(player["rank_score"]) for player in players]
    normalized_scores = [
        float(player["rank_score"]) / (len(players) - 1) for player in players
    ]
    return {
        "seed": seed,
        "event": event_label(view),
        "players": len(players),
        "target_id": target_id,
        "target_seat": target_seat,
        "seat_model_ids": list(seat_model_ids),
        "rank_scores": rank_scores,
        "normalized_rank_scores": normalized_scores,
        "target_normalized_score": normalized_scores[target_seat],
        "target_is_first": rank_scores[target_seat] == max(rank_scores),
        "steps": steps,
    }


def _active_actors(view: dict[str, Any]) -> list[int]:
    from .features import actors_for

    return actors_for(view)


def _row_plan(
    protocol: dict[str, Any], spec: dict[str, Any]
) -> list[tuple[str, str, int, list[str]]]:
    """Returns seed, event, repeat and seat order for one task."""
    target_id = spec["target_id"]
    if spec["mode"] == "duel":
        opponent_id = spec["opponent_id"]
        prefix = protocol["duel"]["seed_prefix"]
        rows: list[tuple[str, str, int, list[str]]] = []
        for event in protocol["duel"]["events"]:
            for repeat in range(int(protocol["duel"]["games_per_event"])):
                seed = f"{prefix}-{event}-{repeat}"
                target_seat = int(_stable_rng(seed).integers(0, 2))
                seats = [opponent_id, opponent_id]
                seats[target_seat] = target_id
                rows.append((seed, event, repeat, seats))
        return rows

    players = int(spec["players"])
    prefix = protocol["mixed"]["seed_prefix"]
    opponent_ids = [row["id"] for row in protocol["opponents"]]
    rows = []
    for event in protocol["mixed"]["events"]:
        for repeat in range(int(protocol["mixed"]["games_per_cell"])):
            seed = f"{prefix}-p{players}-{event}-{repeat}"
            target_seat, opponent_choices = mixed_seat_assignment(
                players, len(opponent_ids), _stable_rng(seed)
            )
            seats = [""] * players
            seats[target_seat] = target_id
            non_target_seats = [seat for seat in range(players) if seat != target_seat]
            for seat, choice in zip(non_target_seats, opponent_choices):
                seats[seat] = opponent_ids[choice]
            rows.append((seed, event, repeat, seats))
    return rows


def run_task(
    protocol: dict[str, Any],
    spec: dict[str, Any],
    out_dir: Path,
    *,
    threads: int = 1,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Runs one deterministic task and atomically saves it for resume."""
    path = task_path(out_dir, spec["id"])
    expected = _games_per_task(protocol, spec)
    if path.is_file() and not overwrite:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("protocol") == protocol["protocol"]
            and payload.get("task", {}).get("id") == spec["id"]
            and len(payload.get("rows", [])) == expected
        ):
            return {"task_id": spec["id"], "games": expected, "cached": True}
        raise ValueError(f"已有任务文件不完整或不属于当前协议：{path}")

    all_entries = _model_entries(protocol)
    plan = _row_plan(protocol, spec)
    if len(plan) != expected:
        raise AssertionError("种子计划与预登记局数不一致")
    target_id = spec["target_id"]
    used_ids: list[str] = [target_id]
    if spec["mode"] == "duel":
        used_ids.append(spec["opponent_id"])
    else:
        used_ids.extend(row["id"] for row in protocol["opponents"])
    used_ids = list(dict.fromkeys(used_ids))
    models, hashes_before = _load_and_check_models(
        [all_entries[model_id] for model_id in used_ids], threads=threads
    )
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with EngineClient() as client:
        for seed, event, repeat, seats in plan:
            row = play_model_table(
                client,
                models,
                seats,
                target_id=target_id,
                seed=seed,
                event=event,
            )
            row["repeat_index"] = repeat
            rows.append(row)
    elapsed = time.perf_counter() - started
    hashes_after = hashes_before.copy()
    for model_id in used_ids:
        actual = _sha256(_model_path(all_entries[model_id]))
        if actual != hashes_before[model_id]:
            raise RuntimeError(f"推理期间模型文件发生变化：{model_id}")
        hashes_after[model_id] = actual
    payload = {
        "protocol": protocol["protocol"],
        "task": spec,
        "games": len(rows),
        "elapsed_seconds": elapsed,
        "threads": threads,
        "model_sha256_before": hashes_before,
        "model_sha256_after": hashes_after,
        "rows": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return {
        "task_id": spec["id"],
        "games": len(rows),
        "cached": False,
        "elapsed_seconds": elapsed,
    }


def _describe(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2:
        raise ValueError("至少需要两局才能计算区间")
    mean = float(array.mean())
    standard_error = float(array.std(ddof=1) / np.sqrt(len(array)))
    return {
        "games": int(len(array)),
        "mean_paired_gain": mean,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
    }


def _read_task(out_dir: Path, task_id: str) -> dict[str, Any]:
    path = task_path(out_dir, task_id)
    if not path.is_file():
        raise FileNotFoundError(f"尚缺任务结果：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_seats(
    seats: list[str], target_id: str, baseline_id: str
) -> list[str]:
    return ["__target__" if seat in {target_id, baseline_id} else seat for seat in seats]


def _paired_game_rows(
    target_payload: dict[str, Any],
    baseline_payload: dict[str, Any],
    *,
    target_id: str,
    baseline_id: str,
) -> list[dict[str, Any]]:
    target_rows = target_payload["rows"]
    baseline_rows = baseline_payload["rows"]
    if len(target_rows) != len(baseline_rows):
        raise ValueError("候选与基线的对局数不一致")
    baseline_by_key = {
        (row["event"], int(row["repeat_index"])): row for row in baseline_rows
    }
    if len(baseline_by_key) != len(baseline_rows):
        raise ValueError("基线对局键重复")
    paired: list[dict[str, Any]] = []
    for row in target_rows:
        key = (row["event"], int(row["repeat_index"]))
        if key not in baseline_by_key:
            raise ValueError(f"候选缺少匹配的基线：{key}")
        baseline = baseline_by_key[key]
        if row["seed"] != baseline["seed"] or row["players"] != baseline["players"]:
            raise ValueError("候选与基线的环境种子或人数不配对")
        if row["target_seat"] != baseline["target_seat"]:
            raise ValueError("候选与基线的目标座位不配对")
        if _canonical_seats(
            row["seat_model_ids"], target_id, baseline_id
        ) != _canonical_seats(
            baseline["seat_model_ids"], target_id, baseline_id
        ):
            raise ValueError("候选与基线的对手座位安排不配对")
        if not np.isclose(
            row["target_normalized_score"],
            row["rank_scores"][row["target_seat"]] / (row["players"] - 1),
        ):
            raise ValueError("候选归一化分数与原始分数不一致")
        if not np.isclose(
            baseline["target_normalized_score"],
            baseline["rank_scores"][baseline["target_seat"]]
            / (baseline["players"] - 1),
        ):
            raise ValueError("基线归一化分数与原始分数不一致")
        paired.append(
            {
                **row,
                "baseline_normalized_score": baseline["target_normalized_score"],
                "paired_gain": row["target_normalized_score"]
                - baseline["target_normalized_score"],
                "opponent_seat_ids": [
                    seat_id
                    for index, seat_id in enumerate(row["seat_model_ids"])
                    if index != row["target_seat"]
                ],
            }
        )
    if len(paired) != len(target_rows):
        raise ValueError("未完全配对")
    return paired


def _slice(
    paired: list[dict[str, Any]], field: str, value: Any
) -> list[dict[str, Any]]:
    return [row for row in paired if row[field] == value]


def _with_absolute_scores(
    description: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        **description,
        "candidate_mean_normalized_score": float(
            np.mean([row["target_normalized_score"] for row in rows])
        ),
        "baseline_mean_normalized_score": float(
            np.mean([row["baseline_normalized_score"] for row in rows])
        ),
        "candidate_first_rate": float(np.mean([row["target_is_first"] for row in rows])),
    }


def _comparison_for_candidate(
    protocol: dict[str, Any], out_dir: Path, target_id: str
) -> dict[str, Any]:
    baseline_id = protocol["baseline"]["id"]
    duel_rows: list[dict[str, Any]] = []
    by_opponent: list[dict[str, Any]] = []
    for opponent in protocol["opponents"]:
        target_payload = _read_task(out_dir, f"duel__{target_id}__{opponent['id']}")
        baseline_payload = _read_task(
            out_dir, f"duel__{baseline_id}__{opponent['id']}"
        )
        paired = _paired_game_rows(
            target_payload,
            baseline_payload,
            target_id=target_id,
            baseline_id=baseline_id,
        )
        if any(row["players"] != 2 for row in paired):
            raise ValueError("duel 任务混入了非两人局")
        duel_rows.extend(paired)
        by_opponent.append(
            {
                "opponent_id": opponent["id"],
                **_with_absolute_scores(
                    _describe([row["paired_gain"] for row in paired]), paired
                ),
            }
        )
    by_duel_event = [
        {
            "event": event,
            **_with_absolute_scores(
                _describe([row["paired_gain"] for row in rows]), rows
            ),
        }
        for event in protocol["duel"]["events"]
        for rows in [_slice(duel_rows, "event", event)]
    ]

    mixed_rows: list[dict[str, Any]] = []
    for players in protocol["mixed"]["players"]:
        target_payload = _read_task(out_dir, f"mixed__{target_id}__p{players}")
        baseline_payload = _read_task(out_dir, f"mixed__{baseline_id}__p{players}")
        paired = _paired_game_rows(
            target_payload,
            baseline_payload,
            target_id=target_id,
            baseline_id=baseline_id,
        )
        if any(row["players"] != players for row in paired):
            raise ValueError("mixed 任务混入了错误的人数")
        if any(len(set(row["opponent_seat_ids"])) < 2 for row in paired):
            raise ValueError("mixed 任务出现少于两种对手的牌桌")
        mixed_rows.extend(paired)
    by_players = [
        {
            "players": players,
            **_with_absolute_scores(
                _describe([row["paired_gain"] for row in rows]), rows
            ),
        }
        for players in protocol["mixed"]["players"]
        for rows in [_slice(mixed_rows, "players", players)]
    ]
    by_mixed_event = [
        {
            "event": event,
            **_with_absolute_scores(
                _describe([row["paired_gain"] for row in rows]), rows
            ),
        }
        for event in protocol["mixed"]["events"]
        for rows in [_slice(mixed_rows, "event", event)]
    ]
    duel_overall = _with_absolute_scores(
        _describe([row["paired_gain"] for row in duel_rows]), duel_rows
    )
    mixed_overall = _with_absolute_scores(
        _describe([row["paired_gain"] for row in mixed_rows]), mixed_rows
    )
    positive_opponents = sum(
        row["mean_paired_gain"] > 0 for row in by_opponent
    )
    positive_players = sum(row["mean_paired_gain"] > 0 for row in by_players)
    broad = (
        duel_overall["ci95_low"] > 0
        and mixed_overall["ci95_low"] > 0
        and positive_opponents >= 4
        and positive_players >= 4
    )
    partial = duel_overall["ci95_low"] > 0 or mixed_overall["ci95_low"] > 0
    if broad:
        classification = "exploratory_broad_positive"
    elif partial:
        classification = "exploratory_partial_positive"
    else:
        classification = "no_positive_signal"
    return {
        "target_id": target_id,
        "classification": classification,
        "duel": {
            "overall": duel_overall,
            "by_opponent": by_opponent,
            "by_event": by_duel_event,
            "opponents_with_positive_gain": positive_opponents,
        },
        "mixed": {
            "overall": mixed_overall,
            "by_players": by_players,
            "by_event": by_mixed_event,
            "players_with_positive_gain": positive_players,
        },
    }


def summarize_protocol(
    protocol: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    """Validates task completeness and computes the pre-registered summaries."""
    specs = task_specs(protocol)
    total_games = 0
    model_ids = set(_model_entries(protocol))
    for spec in specs:
        payload = _read_task(out_dir, spec["id"])
        if payload.get("protocol") != protocol["protocol"]:
            raise ValueError(f"任务协议不一致：{spec['id']}")
        if payload.get("games") != _games_per_task(protocol, spec):
            raise ValueError(f"任务局数不一致：{spec['id']}")
        expected_rows = _games_per_task(protocol, spec)
        if len(payload.get("rows", [])) != expected_rows:
            raise ValueError(f"逐局记录数不一致：{spec['id']}")
        before = payload.get("model_sha256_before", {})
        if before != payload.get("model_sha256_after"):
            raise ValueError(f"任务前后权重哈希不一致：{spec['id']}")
        for model_id, digest in before.items():
            if digest != _model_entries(protocol)[model_id]["sha256"]:
                raise ValueError(f"任务使用了错误权重：{spec['id']} {model_id}")
        total_games += expected_rows
    comparisons = {
        entry["id"]: _comparison_for_candidate(protocol, out_dir, entry["id"])
        for entry in protocol["candidates"]
    }
    return {
        "protocol": protocol["protocol"],
        "status": "complete",
        "summary": {
            "candidate_count": len(protocol["candidates"]),
            "opponent_count": len(protocol["opponents"]),
            "duel_games_per_target_opponent": len(protocol["duel"]["events"])
            * int(protocol["duel"]["games_per_event"]),
            "mixed_games_per_target_player_count": len(protocol["mixed"]["events"])
            * int(protocol["mixed"]["games_per_cell"]),
            "total_games": total_games,
            "task_count": len(specs),
        },
        "comparisons": comparisons,
        "manifest": {
            "baseline": protocol["baseline"],
            "candidates": protocol["candidates"],
            "opponents": protocol["opponents"],
        },
        "interpretation": (
            "只读探索性压力测试；名义95%区间未针对四只候选的多重比较调整。"
            "只对冻结强对手与P1a训练之外的已保存模型作答，不代表人类分布、"
            "不证明共同进化的因果收益，也不构成默认切换。"
        ),
    }
