"""Read-only direct same-table calibration for frozen R1 coevolution models.

The existing quality contrast asks each child and its incumbent to play the
same frozen default on separate but environment-paired games, then subtracts
their paired gains.  This module instead seats the child and incumbent at the
same table, swaps their two seats while holding the environment seed and all
other seats fixed, and measures their normalized-score difference directly.

Only evaluation is implemented here.  The protocol never trains, updates
weights, changes an archive, or promotes a model.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .coevo_stress import (
    _load_and_check_models,
    _model_path,
    _sha256,
    _stable_rng,
    play_model_table,
)
from .engine import EngineClient
from .games import ALL_EVENTS

PROTOCOL = "r1-coevolution-direct-calibration-v1"
DOMAINS = ("duel", "mixed")
VARIANCE_RATIO_THRESHOLD = 0.64
MIN_IMPROVED_PAIRS = 5
NOMINAL_Z_95 = 1.96


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _models_by_id(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for entry in protocol["models"]:
        model_id = str(entry["id"])
        if model_id in result:
            raise ValueError(f"模型 id 重复：{model_id}")
        if len(str(entry["sha256"])) != 64:
            raise ValueError(f"模型 SHA-256 格式错误：{model_id}")
        if not entry.get("path"):
            raise ValueError(f"模型缺少可加载路径：{model_id}")
        result[model_id] = entry
    return result


def load_protocol(path: Path | str) -> dict[str, Any]:
    protocol = _read(Path(path))
    if protocol.get("protocol") != PROTOCOL:
        raise ValueError("不是预登记的直接同桌测量校准协议")
    models = _models_by_id(protocol)
    pairs = protocol.get("pairs", [])
    if len(pairs) != 6:
        raise ValueError("校准固定六对子代/父代")
    children: list[str] = []
    parents: list[str] = []
    for pair in pairs:
        child = str(pair["candidate"])
        parent = str(pair["parent"])
        if child not in models or parent not in models:
            raise ValueError(f"校准对引用未登记模型：{child} / {parent}")
        if child == parent or pair.get("slot") not in (0, 1):
            raise ValueError(f"校准对不合法：{pair}")
        children.append(child)
        parents.append(parent)
    if len(set(children)) != len(children) or len(set(parents)) != 2:
        raise ValueError("每只子代只能测一次，且当前只允许两个固定父代各三子代")
    if any(parents.count(parent) != 3 for parent in set(parents)):
        raise ValueError("两个固定父代必须各对应三只子代")
    opponents = [str(value) for value in protocol.get("opponents", [])]
    if len(opponents) != 6 or len(set(opponents)) != 6:
        raise ValueError("直接混合桌必须固定使用六只旧外部对手")
    if set(opponents) & set(children) or set(opponents) & set(parents):
        raise ValueError("外部填充对手不能与父子测试模型重叠")
    if any(value not in models for value in opponents):
        raise ValueError("存在未登记的外部对手")
    duel = protocol["duel"]
    mixed = protocol["mixed"]
    if int(duel["players"]) != 2 or tuple(duel["events"]) != ALL_EVENTS:
        raise ValueError("直接两人对局固定为父代对子代、覆盖固定顺序九类事件")
    if tuple(mixed["events"]) != ALL_EVENTS or tuple(mixed["players"]) != tuple(range(3, 9)):
        raise ValueError("直接混合桌固定为3至8人、覆盖固定顺序九类事件")
    for config, key in ((duel, "base_pairs_per_event"), (mixed, "base_pairs_per_cell")):
        if not isinstance(config[key], int) or int(config[key]) < 1:
            raise ValueError(f"{key} 必须为正整数")
        if not config.get("seed_prefix"):
            raise ValueError("缺少预登记种子前缀")
    return protocol


def games_per_pair(protocol: dict[str, Any]) -> dict[str, int]:
    duel = (
        len(protocol["duel"]["events"])
        * int(protocol["duel"]["base_pairs_per_event"])
        * 2
    )
    mixed = (
        len(protocol["mixed"]["players"])
        * len(protocol["mixed"]["events"])
        * int(protocol["mixed"]["base_pairs_per_cell"])
        * 2
    )
    return {"duel": duel, "mixed": mixed, "pooled": duel + mixed}


def expected_task_count(protocol: dict[str, Any]) -> int:
    return len(protocol["pairs"]) * (
        len(protocol["duel"]["events"]) + len(protocol["mixed"]["players"])
    )


def task_specs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for pair in protocol["pairs"]:
        for event in protocol["duel"]["events"]:
            specs.append(
                {
                    "id": f"duel__{pair['candidate']}__{pair['parent']}__{event}",
                    "mode": "direct_duel",
                    "pair_id": pair["pair_id"],
                    "candidate_id": pair["candidate"],
                    "parent_id": pair["parent"],
                    "event": event,
                }
            )
        for players in protocol["mixed"]["players"]:
            specs.append(
                {
                    "id": f"mixed__{pair['candidate']}__{pair['parent']}__p{players}",
                    "mode": "direct_mixed",
                    "pair_id": pair["pair_id"],
                    "candidate_id": pair["candidate"],
                    "parent_id": pair["parent"],
                    "players": int(players),
                }
            )
    if len(specs) != expected_task_count(protocol):
        raise AssertionError("直接校准任务数与预登记协议不一致")
    if len({spec["id"] for spec in specs}) != len(specs):
        raise AssertionError("直接校准任务 id 不唯一")
    return specs


def task_path(out_dir: Path, task_id: str) -> Path:
    return out_dir / "tasks" / f"{task_id}.json"


def _expected_task_rows(protocol: dict[str, Any], spec: dict[str, Any]) -> int:
    if spec["mode"] == "direct_duel":
        return int(protocol["duel"]["base_pairs_per_event"]) * 2
    return (
        len(protocol["mixed"]["events"])
        * int(protocol["mixed"]["base_pairs_per_cell"])
        * 2
    )


def _task_plan(
    protocol: dict[str, Any], spec: dict[str, Any]
) -> list[dict[str, Any]]:
    """Returns two seat-swapped games for every pre-registered environment seed."""

    candidate = spec["candidate_id"]
    parent = spec["parent_id"]
    if spec["mode"] == "direct_duel":
        event = spec["event"]
        prefix = protocol["duel"]["seed_prefix"]
        plan: list[dict[str, Any]] = []
        for repeat in range(int(protocol["duel"]["base_pairs_per_event"])):
            seed = f"{prefix}-{candidate}-{parent}-{event}-{repeat}"
            plan.append({"seed": seed, "event": event, "repeat": repeat,
                         "orientation": 0, "seats": [candidate, parent]})
            plan.append({"seed": seed, "event": event, "repeat": repeat,
                         "orientation": 1, "seats": [parent, candidate]})
        return plan

    players = int(spec["players"])
    prefix = protocol["mixed"]["seed_prefix"]
    opponents = [str(value) for value in protocol["opponents"]]
    plan = []
    for event in protocol["mixed"]["events"]:
        for repeat in range(int(protocol["mixed"]["base_pairs_per_cell"])):
            seed = f"{prefix}-{candidate}-{parent}-p{players}-{event}-{repeat}"
            rng = _stable_rng(seed)
            permutation = [int(value) for value in rng.permutation(players)]
            candidate_base, parent_base = permutation[:2]
            remaining = [seat for seat in range(players) if seat not in (candidate_base, parent_base)]
            cycle: list[int] = []
            while len(cycle) < len(remaining):
                cycle.extend(int(value) for value in rng.permutation(len(opponents)))
            slots = [""] * players
            for seat, choice in zip(remaining, cycle):
                slots[seat] = opponents[choice]
            first = list(slots)
            first[candidate_base] = candidate
            first[parent_base] = parent
            second = list(slots)
            second[candidate_base] = parent
            second[parent_base] = candidate
            plan.append({"seed": seed, "event": event, "repeat": repeat,
                         "orientation": 0, "seats": first})
            plan.append({"seed": seed, "event": event, "repeat": repeat,
                         "orientation": 1, "seats": second})
    return plan


def run_task(
    protocol: dict[str, Any],
    spec: dict[str, Any],
    out_dir: Path,
    *,
    threads: int = 1,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Runs one deterministic direct-calibration task and saves every game."""

    path = task_path(out_dir, spec["id"])
    expected = _expected_task_rows(protocol, spec)
    if path.is_file() and not overwrite:
        payload = _read(path)
        if (
            payload.get("protocol") == protocol["protocol"]
            and payload.get("task", {}).get("id") == spec["id"]
            and len(payload.get("rows", [])) == expected
        ):
            return {"task_id": spec["id"], "games": expected, "cached": True}
        raise ValueError(f"已有任务文件不完整或不属于当前协议：{path}")

    plan = _task_plan(protocol, spec)
    if len(plan) != expected:
        raise AssertionError("种子计划与预登记局数不一致")
    models_by_id = _models_by_id(protocol)
    candidate = spec["candidate_id"]
    parent = spec["parent_id"]
    used_ids = [candidate, parent]
    if spec["mode"] == "direct_mixed":
        used_ids.extend(str(value) for value in protocol["opponents"])
    used_ids = list(dict.fromkeys(used_ids))
    models, hashes_before = _load_and_check_models(
        [models_by_id[model_id] for model_id in used_ids], threads=threads
    )
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with EngineClient() as client:
        for item in plan:
            row = play_model_table(
                client,
                models,
                item["seats"],
                target_id=candidate,
                seed=item["seed"],
                event=item["event"],
            )
            parent_seat = item["seats"].index(parent)
            if row["seat_model_ids"][row["target_seat"]] != candidate:
                raise AssertionError("目标座位不是子代")
            if row["seat_model_ids"][parent_seat] != parent:
                raise AssertionError("父代座位记录不一致")
            if row["players"] != len(item["seats"]):
                raise AssertionError("引擎返回人数与座位数不一致")
            parent_score = float(row["normalized_rank_scores"][parent_seat])
            candidate_score = float(row["target_normalized_score"])
            row.update(
                {
                    "pair_id": spec["pair_id"],
                    "candidate_id": candidate,
                    "parent_id": parent,
                    "parent_seat": parent_seat,
                    "candidate_normalized_score": candidate_score,
                    "parent_normalized_score": parent_score,
                    "direct_difference": candidate_score - parent_score,
                    "repeat_index": int(item["repeat"]),
                    "orientation": int(item["orientation"]),
                }
            )
            rows.append(row)
    elapsed = time.perf_counter() - started
    hashes_after = hashes_before.copy()
    for model_id in used_ids:
        actual = _sha256(_model_path(models_by_id[model_id]))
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
    _atomic_json(path, payload)
    return {"task_id": spec["id"], "games": len(rows), "cached": False,
            "elapsed_seconds": elapsed}


def describe(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2:
        raise ValueError("至少需要两个样本才能计算离散度")
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    standard_error = float(sd / math.sqrt(len(array)))
    return {
        "n": int(len(array)),
        "mean": mean,
        "sd": sd,
        "standard_error": standard_error,
        "ci95_low": mean - NOMINAL_Z_95 * standard_error,
        "ci95_high": mean + NOMINAL_Z_95 * standard_error,
    }


def _collect_pair_observations(
    protocol: dict[str, Any], out_dir: Path, spec: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    payload = _read(task_path(out_dir, spec["id"]))
    if payload.get("protocol") != protocol["protocol"] or payload.get("task", {}).get("id") != spec["id"]:
        raise ValueError(f"任务文件元数据不匹配：{spec['id']}")
    rows = payload.get("rows", [])
    expected = _expected_task_rows(protocol, spec)
    if len(rows) != expected:
        raise ValueError(f"任务行数不匹配：{spec['id']} {len(rows)} != {expected}")
    grouped: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["event"]), int(row["repeat_index"]))
        orientation = int(row["orientation"])
        if orientation not in (0, 1):
            raise ValueError(f"未知朝向：{spec['id']} {orientation}")
        orientations = grouped.setdefault(key, {})
        if orientation in orientations:
            raise ValueError(f"同一基础种子朝向重复：{spec['id']} {key}")
        orientations[orientation] = row
    observations_by_event: dict[str, list[dict[str, Any]]] = {}
    for (event, repeat), orientations in sorted(grouped.items()):
        if set(orientations) != {0, 1}:
            raise ValueError(f"基础种子缺少换座配对：{spec['id']} {event} {repeat}")
        first, second = orientations[0], orientations[1]
        for field in ("seed", "players", "candidate_id", "parent_id"):
            if first[field] != second[field]:
                raise ValueError(f"换座配对字段不一致：{field}")
        if first["event"] != event or second["event"] != event:
            raise ValueError("任务事件与逐局事件不一致")
        d0 = float(first["direct_difference"])
        d1 = float(second["direct_difference"])
        observations_by_event.setdefault(event, []).append(
            {
                "event": event,
                "repeat": int(repeat),
                "players": int(first["players"]),
                "seed": str(first["seed"]),
                "difference_orientation_0": d0,
                "difference_orientation_1": d1,
                "paired_difference": (d0 + d1) * 0.5,
                "candidate_score_orientation_0": float(first["candidate_normalized_score"]),
                "candidate_score_orientation_1": float(second["candidate_normalized_score"]),
                "parent_score_orientation_0": float(first["parent_normalized_score"]),
                "parent_score_orientation_1": float(second["parent_normalized_score"]),
            }
        )
    return observations_by_event


def _domain_summary(observations: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(row["paired_difference"]) for row in observations]
    summary = describe(values)
    summary.update(
        {
            "games": len(observations) * 2,
            "base_pairs": len(observations),
            "sd_paired_difference": summary["sd"],
            "equivalent_per_game_sd": math.sqrt(2.0) * float(summary["sd"]),
            "mean_difference_orientation_0": float(
                np.mean([row["difference_orientation_0"] for row in observations])
            ),
            "mean_difference_orientation_1": float(
                np.mean([row["difference_orientation_1"] for row in observations])
            ),
            "candidate_mean_normalized_score": float(
                np.mean(
                    [row["candidate_score_orientation_0"] for row in observations]
                    + [row["candidate_score_orientation_1"] for row in observations]
                )
            ),
            "parent_mean_normalized_score": float(
                np.mean(
                    [row["parent_score_orientation_0"] for row in observations]
                    + [row["parent_score_orientation_1"] for row in observations]
                )
            ),
        }
    )
    return summary


def summarize_protocol(protocol: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    specs = task_specs(protocol)
    by_id = {spec["id"]: spec for spec in specs}
    result: dict[str, Any] = {
        "protocol": PROTOCOL,
        "status": "complete",
        "analysis": "orientation-averaged within-game normalized-score difference, child minus parent",
        "interval": "two-sided nominal 95% normal interval over independent base seeds",
        "pairs": {},
    }
    total_elapsed = 0.0
    for pair in protocol["pairs"]:
        child = pair["candidate"]
        parent = pair["parent"]
        pair_out: dict[str, Any] = {
            "pair_id": pair["pair_id"],
            "generation": pair["generation"],
            "slot": pair["slot"],
            "candidate": child,
            "parent": parent,
        }
        pooled_observations: list[dict[str, Any]] = []
        for domain in DOMAINS:
            observations: list[dict[str, Any]] = []
            for spec in specs:
                if spec["candidate_id"] != child or spec["parent_id"] != parent:
                    continue
                if domain == "duel" and spec["mode"] != "direct_duel":
                    continue
                if domain == "mixed" and spec["mode"] != "direct_mixed":
                    continue
                payload = _read(task_path(out_dir, spec["id"]))
                total_elapsed += float(payload.get("elapsed_seconds", 0.0))
                by_event = _collect_pair_observations(protocol, out_dir, spec)
                for event_values in by_event.values():
                    observations.extend(event_values)
            expected = games_per_pair(protocol)[domain] // 2
            if len(observations) != expected:
                raise ValueError(
                    f"配对观测数不匹配：{child} {domain} {len(observations)} != {expected}"
                )
            domain_summary = _domain_summary(observations)
            by_event_summary = {
                event: _domain_summary(
                    [row for row in observations if row["event"] == event]
                )
                for event in sorted({row["event"] for row in observations})
            }
            domain_summary["by_event"] = by_event_summary
            if domain == "mixed":
                domain_summary["by_players"] = {
                    str(players): _domain_summary(
                        [row for row in observations if int(row["players"]) == int(players)]
                    )
                    for players in sorted({int(row["players"]) for row in observations})
                }
            pair_out[domain] = domain_summary
            pooled_observations.extend(observations)
        pair_out["pooled"] = _domain_summary(pooled_observations)
        result["pairs"][child] = pair_out
    result["games_per_pair"] = games_per_pair(protocol)
    result["total_task_elapsed_seconds"] = total_elapsed
    result["task_count"] = len(specs)
    return result


def _sd_from_prior_overall(stat: dict[str, Any]) -> float:
    half_width = (float(stat["ci95_high"]) - float(stat["ci95_low"])) / 2.0
    standard_error = half_width / NOMINAL_Z_95
    return standard_error * math.sqrt(int(stat["games"]))


def _pearson(left: list[float], right: list[float]) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        rank = (position + end - 1) / 2.0 + 1.0
        for index in order[position:end]:
            result[index] = rank
        position = end
    return result


def _spearman(left: list[float], right: list[float]) -> float:
    return _pearson(_ranks(left), _ranks(right))


def compare_with_prior(
    protocol: dict[str, Any],
    direct_summary: dict[str, Any],
    prior_root: Path,
) -> dict[str, Any]:
    """Compares at equal total evaluated games; this is not a promotion test."""

    prior: dict[str, dict[str, Any]] = {}
    for generation in (1, 2, 3):
        analysis = _read(prior_root / f"analysis-g{generation}.json")
        for contrast in analysis["contrasts"]:
            if contrast.get("label") == "incumbent_gate":
                prior[str(contrast["candidate_id"])] = contrast
    rows: list[dict[str, Any]] = []
    for pair in protocol["pairs"]:
        child = pair["candidate"]
        direct = direct_summary["pairs"][child]
        old = prior.get(child)
        if old is None:
            raise ValueError(f"旧证据缺少子代：{child}")
        for domain in DOMAINS:
            new_stat = direct[domain]
            old_stat = old[domain]["overall"]
            old_games = int(old_stat["games"])
            old_sd = _sd_from_prior_overall(old_stat)
            n_pairs = int(new_stat["base_pairs"])
            # Two seat-swapped games per base seed.  At the same total number
            # of games n=2*base_pairs, direct Var(mean)=sigma_pair^2/base_pairs.
            variance_ratio = 2.0 * float(new_stat["sd_paired_difference"]) ** 2 / old_sd**2
            direct_se = float(new_stat["standard_error"])
            old_se = float(old_stat["ci95_high"]) - float(old_stat["mean_paired_gain"])
            old_se /= NOMINAL_Z_95
            rows.append(
                {
                    "candidate": child,
                    "generation": pair["generation"],
                    "slot": pair["slot"],
                    "domain": domain,
                    "old_games": old_games,
                    "direct_games": int(new_stat["games"]),
                    "old_mean": float(old_stat["mean_paired_gain"]),
                    "direct_mean": float(new_stat["mean"]),
                    "old_sd_per_game": old_sd,
                    "direct_pair_sd": float(new_stat["sd_paired_difference"]),
                    "direct_equivalent_sd_per_game": float(new_stat["equivalent_per_game_sd"]),
                    "old_standard_error": old_se,
                    "direct_standard_error": direct_se,
                    "variance_ratio_at_equal_games": variance_ratio,
                    "standard_error_ratio_at_equal_games": math.sqrt(variance_ratio),
                    "games_ratio_at_equal_precision": variance_ratio,
                    "games_saved_fraction_at_equal_precision": 1.0 - variance_ratio,
                    "old_mde80_points": (NOMINAL_Z_95 + 0.841621) * old_se,
                    "direct_mde80_points": (NOMINAL_Z_95 + 0.841621) * direct_se,
                    "direct_improves_variance": variance_ratio < 1.0,
                    "direct_n_pairs": n_pairs,
                }
            )
    domain_results: dict[str, Any] = {}
    for domain in DOMAINS:
        selected = [row for row in rows if row["domain"] == domain]
        ratios = [row["variance_ratio_at_equal_games"] for row in selected]
        geometric_mean = math.exp(sum(math.log(value) for value in ratios) / len(ratios))
        improved = sum(row["direct_improves_variance"] for row in selected)
        passes = bool(
            geometric_mean <= VARIANCE_RATIO_THRESHOLD
            and improved >= MIN_IMPROVED_PAIRS
        )
        old_means = [row["old_mean"] for row in selected]
        direct_means = [row["direct_mean"] for row in selected]
        domain_results[domain] = {
            "geometric_mean_variance_ratio": geometric_mean,
            "geometric_mean_standard_error_ratio": math.sqrt(geometric_mean),
            "pairs_with_lower_variance": improved,
            "pairs_total": len(selected),
            "criterion_variance_ratio_at_most": VARIANCE_RATIO_THRESHOLD,
            "criterion_min_improved_pairs": MIN_IMPROVED_PAIRS,
            "passes_efficiency_criterion": passes,
            "direction_descriptive": {
                "sign_agreement": sum(
                    (a > 0 and b > 0) or (a < 0 and b < 0) or (a == 0 and b == 0)
                    for a, b in zip(old_means, direct_means)
                ),
                "of_pairs": len(selected),
                "pearson_r": _pearson(old_means, direct_means),
                "spearman_rho": _spearman(old_means, direct_means),
                "note": "不同桌型下的相对强弱，只作方向相容的描述，不作晋级或等价性检验",
            },
        }
    passed_domains = [
        domain for domain in DOMAINS if domain_results[domain]["passes_efficiency_criterion"]
    ]
    if len(passed_domains) == 2:
        classification = "efficient_both_domains"
    elif passed_domains:
        classification = f"efficient_{passed_domains[0]}_only"
    else:
        classification = "not_efficient_by_preregistered_criterion"
    return {
        "protocol": PROTOCOL,
        "status": "exploratory_measurement_calibration_only",
        "note": (
            "比较的是同总对局数下的每对相对差方差；直接同桌是不同桌型，"
            "只用于判断是否值得作为更灵敏的诊断尺，不替代原经默认配对质量门，"
            "不构成晋级、确认或默认切换。"
        ),
        "criterion": {
            "variance_ratio": "2 * Var(direct seat-swapped pair mean) / Var(old paired difference per game)",
            "per_domain_geometric_mean_at_most": VARIANCE_RATIO_THRESHOLD,
            "per_domain_min_pairs_better": MIN_IMPROVED_PAIRS,
            "domain_pairs": 6,
            "multiplicity": "none; nominal descriptive intervals, no significance-based gate",
        },
        "rows": rows,
        "domains": domain_results,
        "passed_domains": passed_domains,
        "classification": classification,
    }


def _float_difference(left: Any, right: Any, path: str = "") -> str | None:
    """Finds a meaningful JSON mismatch, tolerating last-bit float roundoff."""

    if isinstance(left, bool) or isinstance(right, bool):
        return None if left is right else path
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if left == right:
            return None
        if math.isclose(float(left), float(right), rel_tol=1.0e-12, abs_tol=1.0e-9):
            return None
        return path
    if isinstance(left, dict) and isinstance(right, dict):
        if list(left) != list(right):
            return path + ".keys"
        for key in left:
            mismatch = _float_difference(left[key], right[key], f"{path}/{key}")
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return path + ".length"
        for index, (first, second) in enumerate(zip(left, right)):
            mismatch = _float_difference(first, second, f"{path}/{index}")
            if mismatch is not None:
                return mismatch
        return None
    return None if left == right else path


def audit_outputs(
    protocol: dict[str, Any],
    out_dir: Path,
    summary: dict[str, Any],
    comparison: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    specs = task_specs(protocol)
    models = _models_by_id(protocol)
    observed_task_ids: set[str] = set()
    total_rows = 0
    for spec in specs:
        path = task_path(out_dir, spec["id"])
        if not path.is_file():
            errors.append(f"缺任务：{spec['id']}")
            continue
        payload = _read(path)
        if payload.get("protocol") != PROTOCOL or payload.get("task") != spec:
            errors.append(f"任务元数据不一致：{spec['id']}")
        rows = payload.get("rows", [])
        if len(rows) != _expected_task_rows(protocol, spec):
            errors.append(f"任务行数不一致：{spec['id']}")
        if payload.get("model_sha256_before") != payload.get("model_sha256_after"):
            errors.append(f"模型哈希前后变化：{spec['id']}")
        before = payload.get("model_sha256_before", {})
        for model_id, digest in before.items():
            if model_id not in models or models[model_id]["sha256"] != digest:
                errors.append(f"任务模型哈希不属于冻结协议：{spec['id']} {model_id}")
        opponent_ids = set(str(value) for value in protocol["opponents"])
        seen: dict[tuple[str, int, int], int] = {}
        pair_records: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row in rows:
            try:
                candidate = spec["candidate_id"]
                parent = spec["parent_id"]
                players = int(row["players"])
                if row["candidate_id"] != candidate or row["parent_id"] != parent:
                    errors.append(f"行身份错误：{spec['id']}")
                if row["target_id"] != candidate or row["target_seat"] != row["seat_model_ids"].index(candidate):
                    errors.append(f"子代目标座位错误：{spec['id']}")
                if row["seat_model_ids"].count(candidate) != 1 or row["seat_model_ids"].count(parent) != 1:
                    errors.append(f"父子座位数量错误：{spec['id']}")
                if row["seat_model_ids"][int(row["parent_seat"])] != parent:
                    errors.append(f"父代座位错误：{spec['id']}")
                for seat, model_id in enumerate(row["seat_model_ids"]):
                    if model_id in (candidate, parent):
                        continue
                    if model_id not in opponent_ids:
                        errors.append(f"出现未登记填充模型：{model_id}")
                normalized = [float(value) for value in row["normalized_rank_scores"]]
                ranks = [int(value) for value in row["rank_scores"]]
                players = int(row["players"])
                if len(normalized) != players or len(ranks) != players:
                    errors.append(f"分数长度不一致：{spec['id']}")
                if abs(sum(normalized)) > 1e-6:
                    errors.append(f"归一化名次分不守恒：{spec['id']}")
                for value, score in zip(normalized, ranks):
                    if abs(value - score / (players - 1)) > 1e-9:
                        errors.append(f"归一化分与原始分不一致：{spec['id']}")
                cscore = normalized[row["target_seat"]]
                pscore = normalized[int(row["parent_seat"])]
                if abs(cscore - float(row["candidate_normalized_score"])) > 1e-9:
                    errors.append(f"子代分数字段不一致：{spec['id']}")
                if abs(pscore - float(row["parent_normalized_score"])) > 1e-9:
                    errors.append(f"父代分数字段不一致：{spec['id']}")
                if abs((cscore - pscore) - float(row["direct_difference"])) > 1e-9:
                    errors.append(f"直接差字段不一致：{spec['id']}")
                orientation = int(row["orientation"])
                repeat = int(row["repeat_index"])
                key = (str(row["event"]), repeat, orientation)
                seen[key] = seen.get(key, 0) + 1
                pair_records.setdefault((str(row["event"]), repeat), []).append(row)
                if spec["mode"] == "direct_duel":
                    if players != 2 or row["event"] != spec["event"]:
                        errors.append(f"直接两人局元数据错误：{spec['id']}")
                else:
                    if players != int(spec["players"]):
                        errors.append(f"直接混合桌人数错误：{spec['id']}")
            except Exception as error:  # collect every malformed row for audit
                errors.append(f"行验证异常：{spec['id']} {error!r}")
        for (event, repeat), pair_rows in pair_records.items():
            if len(pair_rows) != 2:
                errors.append(f"换座对数量错误：{spec['id']} {event} {repeat}")
                continue
            first, second = sorted(pair_rows, key=lambda row: int(row["orientation"]))
            if {int(first["orientation"]), int(second["orientation"])} != {0, 1}:
                errors.append(f"换座对朝向错误：{spec['id']} {event} {repeat}")
            if first["seed"] != second["seed"] or first["players"] != second["players"]:
                errors.append(f"换座对种子或人数不一致：{spec['id']} {event} {repeat}")
            first_seats = list(first["seat_model_ids"])
            second_seats = list(second["seat_model_ids"])
            cs0, cs1 = int(first["target_seat"]), int(second["target_seat"])
            ps0, ps1 = int(first["parent_seat"]), int(second["parent_seat"])
            if first_seats[cs0] != spec["candidate_id"] or first_seats[ps0] != spec["parent_id"]:
                errors.append(f"正向父子和座位不一致：{spec['id']}")
            if second_seats[cs1] != spec["candidate_id"] or second_seats[ps1] != spec["parent_id"]:
                errors.append(f"反向父子和座位不一致：{spec['id']}")
            for seat in range(len(first_seats)):
                if seat in (cs0, ps0):
                    continue
                if first_seats[seat] != second_seats[seat]:
                    errors.append(f"换座时填充对手变化：{spec['id']} {event} {repeat}")
        for (event, repeat, orientation), count in seen.items():
            if count != 1:
                errors.append(f"朝向记录重复：{spec['id']} {event} {repeat} {orientation}")
        observed_task_ids.add(spec["id"])
        total_rows += len(rows)
    expected_files = {path.name for path in (out_dir / "tasks").glob("*.json")} if (out_dir / "tasks").is_dir() else set()
    extra = sorted(expected_files - {spec["id"] + ".json" for spec in specs})
    if extra:
        errors.append(f"存在额外任务文件：{extra}")
    recomputed: dict[str, Any] | None = None
    summary_recomputed_equal = False
    if not errors:
        recomputed = summarize_protocol(protocol, out_dir)
        mismatch = _float_difference(summary, recomputed)
        summary_recomputed_equal = mismatch is None
        if not summary_recomputed_equal:
            errors.append(f"summary 与本地逐局重算超出浮点容差：{mismatch}")
    if comparison is not None:
        required = {pair["candidate"] for pair in protocol["pairs"]}
        observed = {row["candidate"] for row in comparison.get("rows", [])}
        if observed != required or len(comparison.get("rows", [])) != len(required) * len(DOMAINS):
            errors.append("对照汇总的子代或域数量不完整")
        if comparison.get("protocol") != PROTOCOL:
            errors.append("对照汇总协议不匹配")
    return {
        "protocol": PROTOCOL,
        "passed": not errors,
        "errors": errors,
        "task_count": len(observed_task_ids),
        "expected_task_count": len(specs),
        "total_games": total_rows,
        "summary_recomputed_equal": summary_recomputed_equal,
        "archive_or_default_changed": False,
    }
