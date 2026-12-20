"""Budgeted, one-step lookahead on top of the M2 policy/value network.

The C++ engine remains the only rule judge.  Search enumerates legal actions
through the engine, samples opponent actions from the current policy, and
evaluates resulting public states with the same value network.  It does not
modify model weights or change the default fast path.

See ADR-023 for the algorithm and its information boundary.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .analysis import ModelAnalyzer, analyze_candidates
from .features import (
    action_count,
    action_from_index,
    action_index,
    actors_for,
)

SEARCH_BUDGETS_MS = (1000, 3000, 5000, 30000)
DEFAULT_CANDIDATES_BY_PHASE = {
    "initial": 12,
    "normal": 12,
    "selection": 8,
}
_T_CRITICAL_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


@dataclass(frozen=True)
class SearchConfig:
    """Controls for one search decision."""

    budget_ms: int = 1000
    max_candidates: int | None = None
    max_samples: int | None = None
    seed: int | None = None
    max_rollout_steps: int = 64
    min_probability: float = 0.01
    min_relative_probability: float = 0.25
    min_switch_gain: float = 50.0
    min_samples: int = 3
    normalize_leaf_value: bool = True

    def validate(self) -> None:
        if self.budget_ms <= 0:
            raise ValueError("budget_ms 必须为正数")
        if self.max_candidates is not None and self.max_candidates < 1:
            raise ValueError("max_candidates 必须为正整数")
        if self.max_samples is not None and self.max_samples < 1:
            raise ValueError("max_samples 必须为正整数")
        if self.max_rollout_steps < 1:
            raise ValueError("max_rollout_steps 必须为正整数")
        if not 0.0 <= self.min_probability <= 1.0:
            raise ValueError("min_probability 必须在 0~1 之间")
        if not 0.0 <= self.min_relative_probability <= 1.0:
            raise ValueError("min_relative_probability 必须在 0~1 之间")
        if self.min_switch_gain < 0.0:
            raise ValueError("min_switch_gain 不能为负数")
        if self.min_samples < 1:
            raise ValueError("min_samples 必须为正整数")


@dataclass
class _RunningStats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def standard_error(self) -> float | None:
        if self.count < 2:
            return None
        variance = self.m2 / (self.count - 1)
        return float((max(variance, 0.0) ** 0.5) / (self.count**0.5))


class _Deadline:
    def __init__(self, budget_ms: int) -> None:
        self.started = time.perf_counter()
        self.budget_ms = int(budget_ms)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000.0

    def expired(self) -> bool:
        return self.elapsed_ms() >= self.budget_ms


def _seed_for(state: str, player: int, seed: int | None) -> int:
    if seed is not None:
        return int(seed) & 0xFFFFFFFFFFFFFFFF
    digest = hashlib.sha256(f"{state}:{player}:search".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _legal_probabilities(probabilities: np.ndarray, count: int) -> np.ndarray:
    legal = np.asarray(probabilities[:count], dtype=np.float64)
    total = float(legal.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(count, 1.0 / count, dtype=np.float64)
    return legal / total


def _sample_action_index(
    rng: np.random.Generator,
    probabilities: np.ndarray,
    count: int,
) -> int:
    legal = _legal_probabilities(probabilities, count)
    return int(rng.choice(count, p=legal))


def _action_from_value(
    view: dict[str, Any],
    player: int,
    value: int,
) -> dict[str, int]:
    card_id, position = action_from_index(view, value)
    action = {"player": int(player), "position": int(position)}
    if card_id:
        action["card"] = int(card_id)
    return action


def _candidate_action(
    view: dict[str, Any],
    player: int,
    candidate: dict[str, Any],
) -> dict[str, int]:
    action = {
        "player": int(player),
        "position": int(candidate["position"]),
    }
    if view["phase"] == "selection":
        action["card"] = int(candidate.get("card_id", 0))
    return action


def _candidate_index(view: dict[str, Any], candidate: dict[str, Any]) -> int:
    return action_index(
        view,
        int(candidate.get("card_id", 0)),
        int(candidate["position"]),
    )


def _analysis_by_player(
    client: Any,
    state: str,
    target: int,
    root_candidates: list[dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    analysis = client.call("analyze_all", state=state)
    by_player = {
        int(result["player"]): list(result.get("candidates", []))
        for result in analysis.get("results", [])
    }
    if target not in by_player:
        raise ValueError("当前不是该玩家的行动阶段")
    by_player[target] = root_candidates
    return by_player


def _top_candidates(
    view: dict[str, Any],
    candidates: list[dict[str, Any]],
    probabilities: np.ndarray,
    limit: int,
    min_probability: float,
    min_relative_probability: float,
) -> list[dict[str, Any]]:
    """Keeps the direct-model top choice and plausible alternatives.

    Alternatives below ``min_probability`` are outside the policy's trust
    region for this M3 increment and are not evaluated.  This keeps value-head
    extrapolation on rare actions from dominating a small-sample search.
    """
    ordered = sorted(
        candidates,
        key=lambda item: (
            -float(probabilities[_candidate_index(view, item)]),
            _candidate_index(view, item),
        ),
    )
    if not ordered:
        return []
    selected = [ordered[0]]
    top_probability = float(
        probabilities[_candidate_index(view, ordered[0])]
    )
    threshold = max(
        float(min_probability),
        top_probability * float(min_relative_probability),
    )
    for item in ordered[1:]:
        if len(selected) >= max(1, limit):
            break
        if float(probabilities[_candidate_index(view, item)]) >= threshold:
            selected.append(item)
    return selected


def _t_critical(df: int) -> float:
    if df < 1:
        return float("inf")
    return _T_CRITICAL_975.get(df, 1.96)


def _choose_best_index(
    stats: list[_RunningStats],
    diff_stats: list[_RunningStats] | None,
    config: SearchConfig,
) -> int:
    """Returns the best candidate, only switching on supported improvement.

    The direct-model top action is index 0.  Search only replaces it when the
    search-value gain is at least ``min_switch_gain`` and the lower one-sided
    (two-sided 95% critical value) confidence bound is positive.  Paired
    differences are used when common opponent samples are available.
    """
    if not stats or stats[0].count < config.min_samples:
        return 0
    baseline = stats[0]
    best_index = 0
    best_mean = baseline.mean
    for index in range(1, len(stats)):
        current = stats[index]
        if current.count < config.min_samples:
            continue
        if diff_stats is not None:
            difference = diff_stats[index]
            standard_error = difference.standard_error
            degrees = difference.count - 1
        else:
            standard_error = None
            if current.standard_error is not None and baseline.standard_error is not None:
                standard_error = float(
                    (
                        current.standard_error**2
                        + baseline.standard_error**2
                    )
                    ** 0.5
                )
            degrees = current.count + baseline.count - 2
        gain = current.mean - baseline.mean
        if standard_error is not None:
            lower = gain - _t_critical(degrees) * standard_error
        else:
            lower = float("-inf")
        if (
            gain >= config.min_switch_gain
            and lower > 0.0
            and current.mean > best_mean
        ):
            best_index = index
            best_mean = current.mean
    return best_index


def _target_value(
    analyzer: ModelAnalyzer,
    view: dict[str, Any],
    player: int,
    normalize_value: bool,
) -> float:
    record = next(
        item for item in view.get("players", []) if int(item["id"]) == player
    )
    if bool(view.get("game_over")) or not bool(record.get("alive")):
        return float(record.get("rank_score", 0.0))
    if normalize_value:
        return analyzer.normalized_value(view, player)
    return float(analyzer.raw_values(view, [player])[player])


def _base_result(
    analyzer: ModelAnalyzer,
    view: dict[str, Any],
    player: int,
    candidates: list[dict[str, Any]],
    limit: int,
) -> dict[str, Any]:
    return analyze_candidates(
        analyzer,
        view,
        player,
        candidates,
        limit=limit,
    )


def _finalize(
    result: dict[str, Any],
    view: dict[str, Any],
    candidates: list[dict[str, Any]],
    stats_by_index: dict[int, _RunningStats],
    *,
    chosen_index: int | None,
    sampled: bool,
    config: SearchConfig,
    deadline: _Deadline,
    samples: int,
    rollouts: int,
    deadline_hit: bool,
    seed: int,
    method: str,
    candidate_count: int,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    direct = list(result["candidates"])
    direct_choice = direct[0] if direct else None
    direct_index = _candidate_index(view, direct_choice) if direct_choice else None
    sampled_by_index = stats_by_index

    for item in direct:
        index = _candidate_index(view, item)
        stats = sampled_by_index.get(index)
        item["direct_recommended"] = bool(item.get("recommended"))
        item["search_samples"] = int(stats.count) if stats else 0
        if stats and stats.count:
            item["search_value"] = float(stats.mean)
            standard_error = stats.standard_error
            item["search_stderr"] = standard_error
            item["search_ci95"] = (
                [
                    float(stats.mean - 1.96 * standard_error),
                    float(stats.mean + 1.96 * standard_error),
                ]
                if standard_error is not None
                else None
            )
        else:
            item["search_value"] = None
            item["search_stderr"] = None
            item["search_ci95"] = None
        item["recommended"] = False

    if sampled and chosen_index is not None:
        evaluated = [
            item
            for item in direct
            if stats_by_index.get(_candidate_index(view, item), _RunningStats()).count > 0
        ]
        evaluated.sort(
            key=lambda item: (
                -float(item["search_value"]),
                -float(item.get("model_probability", 0.0)),
                _candidate_index(view, item),
            )
        )
        remaining = [
            item
            for item in direct
            if stats_by_index.get(_candidate_index(view, item), _RunningStats()).count == 0
        ]
        remaining.sort(
            key=lambda item: (
                -float(item.get("model_probability", 0.0)),
                _candidate_index(view, item),
            )
        )
        ordered = evaluated + remaining
        chosen = next(
            item for item in ordered if _candidate_index(view, item) == chosen_index
        )
        chosen["recommended"] = True
    else:
        ordered = direct
        if ordered:
            ordered[0]["recommended"] = True
        chosen = ordered[0] if ordered else None

    limit = max(1, int(result.get("limit", len(ordered))))
    returned = ordered[:limit]
    if chosen is not None and chosen not in returned:
        returned = [chosen] + returned[: max(0, limit - 1)]

    recommendation = None
    if chosen is not None:
        recommendation = {
            "position": int(chosen["position"]),
            "card_id": int(chosen.get("card_id", 0)),
            "discard": bool(chosen.get("discard", False)),
            "search_value": chosen.get("search_value"),
            "search_ci95": chosen.get("search_ci95"),
            "model_probability": chosen.get("model_probability"),
        }
    result["candidates"] = returned
    result["analyzer"] = "search" if sampled else "model"
    result["recommendation"] = recommendation
    result["direct_recommendation"] = (
        {
            "position": int(direct_choice["position"]),
            "card_id": int(direct_choice.get("card_id", 0)),
            "model_probability": direct_choice.get("model_probability"),
        }
        if direct_choice is not None
        else None
    )
    result["recommendation_changed"] = bool(
        sampled
        and chosen_index is not None
        and direct_index is not None
        and chosen_index != direct_index
    )
    result["search"] = {
        "budget_ms": int(config.budget_ms),
        "elapsed_ms": deadline.elapsed_ms(),
        "samples": int(samples),
        "rollouts": int(rollouts),
        "candidates_evaluated": int(candidate_count),
        "deadline_hit": bool(deadline_hit),
        "seed": int(seed),
        "max_candidates": (
            int(config.max_candidates)
            if config.max_candidates is not None
            else DEFAULT_CANDIDATES_BY_PHASE.get(str(view["phase"]), 8)
        ),
        "max_samples": int(config.max_samples) if config.max_samples is not None else None,
        "method": method,
        "fallback": not sampled,
        "fallback_reason": fallback_reason,
        "min_probability": float(config.min_probability),
        "min_relative_probability": float(config.min_relative_probability),
        "min_switch_gain": float(config.min_switch_gain),
        "min_samples": int(config.min_samples),
        "value_normalization": (
            "zero_sum" if config.normalize_leaf_value else "raw"
        ),
        "disagreement": bool(
            sampled
            and chosen_index is not None
            and direct_index is not None
            and chosen_index != direct_index
        ),
    }
    if sampled:
        calibration_note = (
            "搜索叶子值已做零和校准"
            if config.normalize_leaf_value
            else "搜索叶子使用原始价值，直接预测仍为校准值"
        )
        result["note"] = (
            f"{result.get('model_name', '模型')} 搜索分析：预算 {config.budget_ms}ms，"
            f"完成 {samples} 组采样、{rollouts} 次推演，比较 {candidate_count} 个候选；"
            f"推荐行动按搜索估计排序；{calibration_note}，非规则裁判。"
        )
    else:
        reason = fallback_reason or "预算内未完成完整采样"
        result["note"] = (
            f"{result.get('model_name', '模型')} 搜索未完成（{reason}），"
            "已回退到直接模型排序。数值为学习模型估计并已做零和校准，非规则裁判。"
        )
    result["limit"] = limit
    return result


def _search_simultaneous(
    analyzer: ModelAnalyzer,
    client: Any,
    state: str,
    view: dict[str, Any],
    player: int,
    candidates: list[dict[str, Any]],
    config: SearchConfig,
    deadline: _Deadline,
    rng: np.random.Generator,
) -> dict[str, Any]:
    actors = actors_for(view)
    by_player = _analysis_by_player(client, state, player, candidates)
    count = action_count(view)
    probabilities: dict[int, np.ndarray] = {}
    for actor in actors:
        actor_candidates = by_player.get(actor)
        if not actor_candidates:
            raise ValueError(f"引擎没有返回玩家 {actor + 1} 的候选行动")
        actor_probabilities, _ = analyzer.score(view, actor, actor_candidates)
        probabilities[actor] = _legal_probabilities(actor_probabilities, count)

    target_candidates = by_player[player]
    own_probabilities = _legal_probabilities(
        analyzer.score(view, player, target_candidates)[0],
        count,
    )
    candidate_limit = (
        int(config.max_candidates)
        if config.max_candidates is not None
        else DEFAULT_CANDIDATES_BY_PHASE.get(str(view["phase"]), 12)
    )
    selected = _top_candidates(
        view,
        target_candidates,
        own_probabilities,
        candidate_limit,
        config.min_probability,
        config.min_relative_probability,
    )
    if len(selected) < 2:
        return _finalize(
            _base_result(analyzer, view, player, candidates, len(candidates)),
            view,
            candidates,
            {},
            chosen_index=None,
            sampled=False,
            config=config,
            deadline=deadline,
            samples=0,
            rollouts=0,
            deadline_hit=False,
            seed=0,
            method="one_step_opponent_sampling",
            candidate_count=len(selected),
            fallback_reason="策略信任区间内没有可比较的候选",
        )
    candidate_indexes = [_candidate_index(view, item) for item in selected]
    stats = [_RunningStats() for _ in selected]
    diff_stats = [_RunningStats() for _ in selected]
    opponents = [actor for actor in actors if actor != player]
    sample_cap = 1 if not opponents else config.max_samples
    samples = 0
    rollouts = 0
    deadline_hit = False

    while True:
        if sample_cap is not None and samples >= sample_cap:
            break
        if deadline.expired():
            deadline_hit = True
            break

        sampled_actions: dict[int, dict[str, int]] = {}
        for actor in opponents:
            actor_index = _sample_action_index(rng, probabilities[actor], count)
            sampled_actions[actor] = _action_from_value(view, actor, actor_index)

        sample_values: list[float] = []
        completed = True
        for candidate in selected:
            if deadline.expired():
                deadline_hit = True
                completed = False
                break
            actions: list[dict[str, int]] = []
            for actor in actors:
                if actor == player:
                    actions.append(_candidate_action(view, player, candidate))
                else:
                    actions.append(sampled_actions[actor])
            response = client.call("step", state=state, actions=actions)
            leaf_view = response["view"]
            sample_values.append(
                _target_value(
                    analyzer,
                    leaf_view,
                    player,
                    config.normalize_leaf_value,
                )
            )
            rollouts += 1
        if not completed:
            break
        for running, value in zip(stats, sample_values):
            running.add(value)
        baseline_value = sample_values[0]
        for running, value in zip(diff_stats, sample_values):
            running.add(value - baseline_value)
        samples += 1

    if samples == 0:
        return _finalize(
            _base_result(analyzer, view, player, candidates, len(candidates)),
            view,
            candidates,
            {},
            chosen_index=None,
            sampled=False,
            config=config,
            deadline=deadline,
            samples=0,
            rollouts=rollouts,
            deadline_hit=deadline_hit,
            seed=0,
            method="one_step_opponent_sampling",
            candidate_count=len(selected),
            fallback_reason="预算内未完成一组完整候选比较",
        )

    chosen_position = _choose_best_index(stats, diff_stats, config)
    stats_by_index = {
        candidate_indexes[index]: stats[index] for index in range(len(selected))
    }
    result = _base_result(analyzer, view, player, candidates, len(candidates))
    # _finalize expects the seed passed in; recompute a stable value from the
    # caller-supplied seed via the search metadata after the fact would lose it.
    # The seed is stored by the caller in the result after finalization.
    result = _finalize(
        result,
        view,
        candidates,
        stats_by_index,
        chosen_index=candidate_indexes[chosen_position],
        sampled=True,
        config=config,
        deadline=deadline,
        samples=samples,
        rollouts=rollouts,
        deadline_hit=deadline_hit,
        seed=0,
        method="one_step_opponent_sampling",
        candidate_count=len(selected),
    )
    return result


def _search_selection(
    analyzer: ModelAnalyzer,
    client: Any,
    state: str,
    view: dict[str, Any],
    player: int,
    candidates: list[dict[str, Any]],
    config: SearchConfig,
    deadline: _Deadline,
    rng: np.random.Generator,
) -> dict[str, Any]:
    count = action_count(view)
    own_probabilities = _legal_probabilities(
        analyzer.score(view, player, candidates)[0],
        count,
    )
    candidate_limit = (
        int(config.max_candidates)
        if config.max_candidates is not None
        else DEFAULT_CANDIDATES_BY_PHASE.get("selection", 8)
    )
    selected = _top_candidates(
        view,
        candidates,
        own_probabilities,
        candidate_limit,
        config.min_probability,
        config.min_relative_probability,
    )
    if len(selected) < 2:
        return _finalize(
            _base_result(analyzer, view, player, candidates, len(candidates)),
            view,
            candidates,
            {},
            chosen_index=None,
            sampled=False,
            config=config,
            deadline=deadline,
            samples=0,
            rollouts=0,
            deadline_hit=False,
            seed=0,
            method="selection_round_continuation",
            candidate_count=len(selected),
            fallback_reason="策略信任区间内没有可比较的候选",
        )
    candidate_indexes = [_candidate_index(view, item) for item in selected]
    stats = [_RunningStats() for _ in selected]
    samples = 0
    rollouts = 0
    deadline_hit = False

    while True:
        if config.max_samples is not None and samples >= config.max_samples:
            break
        if deadline.expired():
            deadline_hit = True
            break

        sample_values: list[float] = []
        completed = True
        for candidate in selected:
            if deadline.expired():
                deadline_hit = True
                completed = False
                break
            response = client.call(
                "step",
                state=state,
                actions=[_candidate_action(view, player, candidate)],
            )
            rollouts += 1
            leaf_state = response["state"]
            leaf_view = response["view"]
            steps = 0
            while (
                not leaf_view.get("game_over")
                and leaf_view.get("phase") == "selection"
            ):
                if deadline.expired() or steps >= config.max_rollout_steps:
                    deadline_hit = deadline.expired()
                    completed = False
                    break
                actor = int(leaf_view.get("selection_current", -1))
                if actor < 0:
                    completed = False
                    break
                actor_analysis = client.call(
                    "analyze",
                    state=leaf_state,
                    player=actor,
                    limit=180,
                )
                actor_candidates = actor_analysis.get("candidates", [])
                if not actor_candidates:
                    completed = False
                    break
                actor_probabilities, _ = analyzer.score(
                    leaf_view,
                    actor,
                    actor_candidates,
                )
                actor_count = action_count(leaf_view)
                actor_index = _sample_action_index(
                    rng,
                    actor_probabilities,
                    actor_count,
                )
                action = _action_from_value(leaf_view, actor, actor_index)
                response = client.call(
                    "step",
                    state=leaf_state,
                    actions=[action],
                )
                rollouts += 1
                leaf_state = response["state"]
                leaf_view = response["view"]
                steps += 1
            if not completed:
                break
            sample_values.append(
                _target_value(
                    analyzer,
                    leaf_view,
                    player,
                    config.normalize_leaf_value,
                )
            )
        if not completed:
            break
        for running, value in zip(stats, sample_values):
            running.add(value)
        samples += 1

    if samples == 0:
        return _finalize(
            _base_result(analyzer, view, player, candidates, len(candidates)),
            view,
            candidates,
            {},
            chosen_index=None,
            sampled=False,
            config=config,
            deadline=deadline,
            samples=0,
            rollouts=rollouts,
            deadline_hit=deadline_hit,
            seed=0,
            method="selection_round_continuation",
            candidate_count=len(selected),
            fallback_reason="预算内未完成一组完整选秀推演",
        )

    chosen_position = _choose_best_index(stats, None, config)
    stats_by_index = {
        candidate_indexes[index]: stats[index] for index in range(len(selected))
    }
    result = _base_result(analyzer, view, player, candidates, len(candidates))
    return _finalize(
        result,
        view,
        candidates,
        stats_by_index,
        chosen_index=candidate_indexes[chosen_position],
        sampled=True,
        config=config,
        deadline=deadline,
        samples=samples,
        rollouts=rollouts,
        deadline_hit=deadline_hit,
        seed=0,
        method="selection_round_continuation",
        candidate_count=len(selected),
    )


def search_decision(
    analyzer: ModelAnalyzer,
    client: Any,
    state: str,
    player: int,
    *,
    candidates: list[dict[str, Any]] | None = None,
    config: SearchConfig | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Runs one budgeted search decision and returns a displayable analysis.

    ``state`` is the opaque engine state.  The engine enumerates all legal
    actions.  The returned dictionary follows the workbench analysis shape and
    adds ``recommendation``, ``direct_recommendation`` and ``search``.
    """
    config = config or SearchConfig()
    config.validate()
    if limit < 1:
        raise ValueError("limit 必须为正整数")
    deadline = _Deadline(config.budget_ms)
    view_response = client.call("view_state", state=state)
    view = view_response["view"]
    if view.get("game_over"):
        raise ValueError("对局已经结束，无法搜索")
    actors = actors_for(view)
    target = int(player)
    if target not in actors:
        raise ValueError("当前不是该玩家的行动阶段")
    if candidates is None:
        analysis = client.call("analyze", state=state, player=target, limit=180)
        candidates = list(analysis.get("candidates", []))
    if not candidates:
        raise ValueError("没有可分析的候选行动")
    if len(candidates) != action_count(view):
        raise ValueError(
            f"候选行动不完整：{len(candidates)} != {action_count(view)}"
        )
    seed = _seed_for(state, target, config.seed)
    rng = np.random.default_rng(seed)
    if view["phase"] == "selection":
        result = _search_selection(
            analyzer,
            client,
            state,
            view,
            target,
            candidates,
            config,
            deadline,
            rng,
        )
    else:
        result = _search_simultaneous(
            analyzer,
            client,
            state,
            view,
            target,
            candidates,
            config,
            deadline,
            rng,
        )
    result["search"]["seed"] = int(seed)
    result["player"] = target
    result["phase"] = view["phase"]
    result["phase_name"] = view.get("phase_name", view["phase"])
    result["round"] = view.get("round", 0)
    result["state"] = state
    returned = list(result.get("candidates", []))[:limit]
    chosen = next(
        (item for item in result.get("candidates", []) if item.get("recommended")),
        None,
    )
    if chosen is not None and chosen not in returned:
        returned = [chosen] + returned[: max(0, limit - 1)]
    result["candidates"] = returned
    result["limit"] = int(limit)
    return result
