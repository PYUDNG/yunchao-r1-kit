"""Read-only counterfactual diagnostics for the v6 public-information tail.

The diagnostics never edit the engine state used to continue a game.  They
build temporary views with a different, physically valid v6 public tail, check
that the older feature prefix is byte-for-byte unchanged, and compare the
fixed model's policy and value outputs on the original and alternative views.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .features import (
    EVENT_KEYS,
    FEATURE_DIM_V5,
    NORMAL_CARD_TYPES,
    PHASES,
    POOL_CARD_TYPE_COUNT,
)
from .games import ALL_EVENTS

WILD_TYPE = POOL_CARD_TYPE_COUNT - 1
POOL_VARIANTS = (
    "pool1_reshuffle",
    "pool2_reshuffle",
    "pool1_stress",
)
COUNTERFACTUALS = POOL_VARIANTS + ("selection_tie_order",)

# Effect-size labels only; none of these thresholds is an advancement gate.
MEAN_TV_SMALL = 0.002
ARGMAX_SMALL = 0.002
MEAN_TV_CLEAR = 0.01
ARGMAX_CLEAR = 0.01
CLUSTER_BOOTSTRAP_SAMPLES = 1000
CLUSTER_BOOTSTRAP_SEED = 20261218


def event_pool_capacities(event_key: str) -> np.ndarray:
    """Returns the original per-type capacities of both pools for one event."""
    if event_key not in EVENT_KEYS:
        raise ValueError(f"未知事件：{event_key!r}")
    capacity = np.zeros((2, POOL_CARD_TYPE_COUNT), dtype=np.int16)
    missing_vertical = {
        "big_coming": 1,
        "polarization": 5,
        "big_gone": 9,
    }.get(event_key)
    for index, card in enumerate(NORMAL_CARD_TYPES):
        if missing_vertical is None or int(card[1]) != missing_vertical:
            capacity[:, index] = 2
    colorful = event_key in ("palette", "april_fool")
    capacity[0, WILD_TYPE] = 5 if colorful else 2
    capacity[1, WILD_TYPE] = 3 if colorful else 0
    return capacity


def card_type_index(card: Any) -> int:
    """Maps an engine card triple to the v6 card-type index."""
    values = tuple(int(value) for value in card)
    if values == (10, 10, 10):
        return WILD_TYPE
    try:
        return NORMAL_CARD_TYPES.index(values)
    except ValueError as error:
        raise ValueError(f"未知牌面：{values!r}") from error


def _event_key(view: dict[str, Any]) -> str:
    event = view.get("event")
    return str(event.get("key")) if isinstance(event, dict) else str(event)


def validate_pool_counts(
    event_key: str,
    pool: int,
    counts: np.ndarray,
    *,
    next_target: int | None = None,
) -> None:
    """Fails loudly if a proposed counterfactual pool is not physically possible."""
    if pool not in (1, 2):
        raise ValueError(f"牌池只能为 1 或 2，收到 {pool}")
    values = np.asarray(counts)
    if values.shape != (POOL_CARD_TYPE_COUNT,):
        raise ValueError(f"牌池计数维度错误：{values.shape}")
    if np.any(values < 0):
        raise ValueError("牌池计数不能为负")
    caps = event_pool_capacities(event_key)[pool - 1]
    if pool == 1:
        # Pool 1 is drawn without reinsertion, so its original per-type
        # capacities remain hard upper bounds for the rest of the game.
        if np.any(values > caps):
            raise ValueError("牌池 1 计数超过该事件该池的初始份数上限")
    else:
        # The engine's balanced draw reinserts unused candidates into pool 2.
        # Its internal vector can therefore grow and a type can legitimately
        # have more than its initial two copies (observed 4 in a probe).  Only
        # card types that never occur for the event are forbidden here; total,
        # wild count and multiset preservation are checked by the caller.
        forbidden = [index for index in range(WILD_TYPE) if int(caps[index]) == 0]
        if any(int(values[index]) != 0 for index in forbidden):
            raise ValueError("牌池 2 出现了该事件一开始就禁止的牌型")
    if next_target is not None:
        if not 0 <= int(next_target) < WILD_TYPE:
            raise ValueError("已公开的下一张牌必须是普通牌")
        if int(values[int(next_target)]) < 1:
            raise ValueError("反事实删掉了已公开的下一张牌")


def _pool_view(
    view: dict[str, Any],
    pool: int,
    counts: np.ndarray,
) -> dict[str, Any]:
    alternative = dict(view)
    alternative[f"pool{pool}_remaining_counts"] = [int(value) for value in counts]
    return alternative


def pool_counterfactual_view(
    view: dict[str, Any],
    pool: int,
    *,
    stress: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Builds one valid alternative remaining composition for a pool.

    ``stress=False`` permutes the actual remaining count multiset among the
    event's allowed normal card types.  ``stress=True`` instead fills allowed
    normal types to their original capacities in a random order while keeping
    the total and the wild count unchanged.  In both cases the public
    ``next_card`` must remain present in pool 1 when it is known.
    """
    event_key = _event_key(view)
    if stress and pool != 1:
        raise ValueError("物理上限已知的极端构成压力测试仅适用于牌池 1")
    key = f"pool{pool}_remaining_counts"
    actual = np.asarray(view[key], dtype=np.int64)
    total = int(actual.sum())
    if total != int(view[f"pool{pool}_remaining"]):
        raise ValueError(
            f"牌池 {pool} 计数和 {total} 与公开剩余总数 "
            f"{view[f'pool{pool}_remaining']} 不一致"
        )
    caps = event_pool_capacities(event_key)[pool - 1].astype(np.int64)
    allowed = [index for index in range(WILD_TYPE) if int(caps[index]) > 0]
    validate_pool_counts(event_key, pool, actual)

    next_target: int | None = None
    if pool == 1 and view.get("next_card") is not None:
        next_target = card_type_index(view["next_card"])
        if next_target == WILD_TYPE:
            if int(actual[WILD_TYPE]) < 1:
                raise ValueError("已公开的下一张赖子不在剩余池中")
            # The wild count is preserved by every operation below, so its
            # known next card stays present without a separate normal-type
            # constraint.
            next_target = None

    alternative = actual.copy()
    if not stress:
        values = [int(actual[index]) for index in allowed]
        if next_target is None:
            rng.shuffle(values)
            alternative[allowed] = values
        else:
            positive = [index for index in allowed if int(actual[index]) > 0]
            chosen_value = int(actual[int(rng.choice(positive))])
            values.remove(chosen_value)
            rng.shuffle(values)
            alternative[next_target] = chosen_value
            other = [index for index in allowed if index != next_target]
            alternative[other] = values
            if sorted(int(value) for value in alternative[allowed]) != sorted(
                int(value) for value in actual[allowed]
            ):
                raise AssertionError("牌池置换没有保留张数多重集")
    else:
        alternative[:WILD_TYPE] = 0
        remaining = total - int(actual[WILD_TYPE])
        if next_target is not None:
            alternative[next_target] = 1
            remaining -= 1
        for index in rng.permutation(np.asarray(allowed, dtype=np.int64)):
            index = int(index)
            room = int(caps[index] - alternative[index])
            if room <= 0:
                continue
            addition = min(room, remaining)
            alternative[index] += addition
            remaining -= addition
            if remaining == 0:
                break
        if remaining != 0:
            raise ValueError("无法在牌型上限内分配剩余牌池总数")
        alternative[WILD_TYPE] = actual[WILD_TYPE]

    validate_pool_counts(
        event_key,
        pool,
        alternative,
        next_target=next_target if pool == 1 else None,
    )
    if int(alternative.sum()) != total:
        raise AssertionError("反事实改变了牌池剩余总数")
    if int(alternative[WILD_TYPE]) != int(actual[WILD_TYPE]):
        raise AssertionError("反事实改变了赖子剩余数")
    return _pool_view(view, pool, alternative)


def selection_tie_counterfactual(
    view: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[dict[str, Any] | None, bool]:
    """Permutes only rule-equivalent future selection order ties.

    Returns ``(alternative_view, has_tie)``.  The first remaining/current
    player never moves.  Players with different ``(hp, total_score)`` never
    exchange positions.  A non-``None`` alternative always differs from the
    original order.
    """
    if str(view.get("phase")) != "selection":
        return None, False
    order = [int(value) for value in view.get("selection_order", [])]
    remaining = [int(value) for value in view.get("selection_remaining", [])]
    current = int(view.get("selection_current", -1))
    if not remaining or current < 0 or remaining[0] != current:
        raise ValueError("选秀顺序与当前行动者不一致")
    if not set(remaining).issubset(set(order)):
        raise ValueError("selection_remaining 不是 selection_order 的子集")
    players = {int(player["id"]): player for player in view["players"]}
    future = remaining[1:]
    groups: dict[tuple[int, int], list[int]] = {}
    for player_id in future:
        player = players[player_id]
        tie_key = (int(player.get("hp", 0)), int(player.get("total_score", 0)))
        groups.setdefault(tie_key, []).append(player_id)
    tie_groups = [ids for ids in groups.values() if len(ids) > 1]
    if not tie_groups:
        return None, False

    position = {player_id: index for index, player_id in enumerate(order)}
    new_order = list(order)
    for ids in tie_groups:
        shuffled = list(ids)
        rng.shuffle(shuffled)
        if shuffled == ids:
            shuffled = shuffled[1:] + shuffled[:1]
        original_positions = [position[player_id] for player_id in ids]
        for target_position, player_id in zip(original_positions, shuffled):
            new_order[target_position] = player_id
    new_remaining_set = set(remaining)
    new_remaining = [
        player_id for player_id in new_order if player_id in new_remaining_set
    ]
    if new_remaining[0] != current:
        raise AssertionError("并列顺位反事实改变了当前行动者")
    if set(new_remaining) != set(remaining):
        raise AssertionError("并列顺位反事实改变了剩余玩家集合")
    if new_order == order:
        raise AssertionError("检测到并列组后仍生成了完全相同的新顺位")
    alternative = dict(view)
    alternative["selection_order"] = new_order
    alternative["selection_remaining"] = new_remaining
    return alternative, True


def policy_value_changes(
    original_log_probs: torch.Tensor,
    original_values: torch.Tensor,
    alternative_log_probs: torch.Tensor,
    alternative_values: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Computes per-row policy/value response metrics on the legal support."""
    original_probabilities = original_log_probs.exp()
    alternative_probabilities = alternative_log_probs.exp()
    total_variation = 0.5 * torch.abs(
        original_probabilities - alternative_probabilities
    ).sum(dim=-1)
    divergence = (
        original_probabilities * (original_log_probs - alternative_log_probs)
    ).sum(dim=-1)
    original_entropy = -(
        original_probabilities * original_log_probs
    ).sum(dim=-1)
    argmax_changed = original_log_probs.argmax(dim=-1) != alternative_log_probs.argmax(
        dim=-1
    )
    value_delta = alternative_values - original_values
    return {
        "tv": total_variation,
        "kl": divergence,
        "original_entropy": original_entropy,
        "argmax_changed": argmax_changed,
        "value_delta": value_delta,
        "abs_value_delta": value_delta.abs(),
    }


def _cluster_bootstrap_mean(
    game_ids: np.ndarray,
    values: np.ndarray,
    *,
    seed: int,
    samples: int = CLUSTER_BOOTSTRAP_SAMPLES,
) -> list[float] | None:
    """95% percentile CI resampling complete game clusters."""
    if len(values) == 0:
        return None
    _, inverse = np.unique(game_ids, return_inverse=True)
    groups = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=groups).astype(np.float64)
    sums = np.bincount(inverse, weights=values.astype(np.float64), minlength=groups)
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, groups, size=(int(samples), groups))
    denominators = counts[indices].sum(axis=1)
    means = sums[indices].sum(axis=1) / denominators
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(low), float(high)]


def _finite(value: float | np.floating[Any]) -> float:
    return float(value)


def summarize_rows(
    rows: dict[str, np.ndarray],
    *,
    bootstrap_seed: int = CLUSTER_BOOTSTRAP_SEED,
    bootstrap_samples: int = CLUSTER_BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Summarizes one counterfactual variant's per-decision rows."""
    count = int(len(rows["tv"]))
    if count == 0:
        return {"decisions": 0, "games": 0}
    game_ids = rows["game_id"]
    players = rows["players"].astype(np.float64)
    original_value = rows["original_value"].astype(np.float64)
    value_delta = rows["value_delta"].astype(np.float64)
    abs_value_delta = rows["abs_value_delta"].astype(np.float64)
    original_rms = float(np.sqrt(np.mean(original_value * original_value)))
    delta_rms = float(np.sqrt(np.mean(value_delta * value_delta)))
    result: dict[str, Any] = {
        "decisions": count,
        "games": int(len(np.unique(game_ids))),
        "mean_tv": _finite(rows["tv"].mean()),
        "mean_tv_ci95": _cluster_bootstrap_mean(
            game_ids,
            rows["tv"],
            seed=bootstrap_seed,
            samples=bootstrap_samples,
        ),
        "tv_p50": _finite(np.percentile(rows["tv"], 50)),
        "tv_p90": _finite(np.percentile(rows["tv"], 90)),
        "tv_p99": _finite(np.percentile(rows["tv"], 99)),
        "mean_kl_nats": _finite(rows["kl"].mean()),
        "mean_kl_ci95": _cluster_bootstrap_mean(
            game_ids,
            rows["kl"],
            seed=bootstrap_seed,
            samples=bootstrap_samples,
        ),
        "argmax_changed_rate": _finite(rows["argmax_changed"].mean()),
        "argmax_changed_ci95": _cluster_bootstrap_mean(
            game_ids,
            rows["argmax_changed"].astype(np.float64),
            seed=bootstrap_seed,
            samples=bootstrap_samples,
        ),
        "mean_abs_value_delta": _finite(abs_value_delta.mean()),
        "mean_abs_value_delta_ci95": _cluster_bootstrap_mean(
            game_ids,
            abs_value_delta,
            seed=bootstrap_seed,
            samples=bootstrap_samples,
        ),
        "mean_abs_value_delta_per_player": _finite(
            (abs_value_delta / (players - 1.0)).mean()
        ),
        "mean_signed_value_delta": _finite(value_delta.mean()),
        "abs_value_delta_p50": _finite(np.percentile(abs_value_delta, 50)),
        "abs_value_delta_p90": _finite(np.percentile(abs_value_delta, 90)),
        "original_value_rms": original_rms,
        "value_delta_rms": delta_rms,
        "value_delta_rms_ratio": (
            delta_rms / original_rms if original_rms > 1e-12 else None
        ),
        "original_entropy_mean": _finite(rows["original_entropy"].mean()),
        "original_entropy_p50": _finite(np.percentile(rows["original_entropy"], 50)),
    }
    return result


def effect_label(summary: dict[str, Any]) -> str:
    """Pre-registered descriptive label; deliberately not an advancement gate."""
    if not summary.get("decisions"):
        return "无可用反事实决策"
    tv = float(summary["mean_tv"])
    argmax = float(summary["argmax_changed_rate"])
    if tv >= MEAN_TV_CLEAR or argmax >= ARGMAX_CLEAR:
        return "清楚响应"
    if tv < MEAN_TV_SMALL and argmax < ARGMAX_SMALL:
        return "很小"
    return "弱/不确定"


def summarize_variants(
    variants: dict[str, dict[str, np.ndarray]],
    *,
    bootstrap_seed: int = CLUSTER_BOOTSTRAP_SEED,
    bootstrap_samples: int = CLUSTER_BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    """Overall, phase, player-count and event summaries for all variants."""
    report: dict[str, Any] = {}
    for name, rows in variants.items():
        overall = summarize_rows(
            rows,
            bootstrap_seed=bootstrap_seed,
            bootstrap_samples=bootstrap_samples,
        )
        overall["effect_label"] = effect_label(overall)
        entry: dict[str, Any] = {"overall": overall}
        for label, values in (
            ("by_phase", rows.get("phase")),
            ("by_players", rows.get("players")),
            ("by_event", rows.get("event_index")),
        ):
            if values is None:
                continue
            groups: dict[str, Any] = {}
            for value in sorted(np.unique(values).tolist()):
                mask = values == value
                selected = {
                    key: array[mask]
                    for key, array in rows.items()
                    if isinstance(array, np.ndarray) and array.ndim == 1
                }
                group = summarize_rows(
                    selected,
                    bootstrap_seed=bootstrap_seed,
                    bootstrap_samples=bootstrap_samples,
                )
                if label == "by_phase":
                    key = PHASES[int(value)]
                    group["effect_label"] = effect_label(group)
                elif label == "by_players":
                    key = str(int(value))
                else:
                    key = ALL_EVENTS[int(value)]
                groups[key] = group
            entry[label] = groups
        report[name] = entry
    return report


def first_layer_tail_audit(model: torch.nn.Module) -> dict[str, Any]:
    """Checks that the appended v6 input columns received non-zero weights.

    Non-zero weights only show that gradients reached the new columns; they do
    not show that those inputs are effective or beneficial.
    """
    weight = model.trunk[0].weight.detach().cpu().numpy()  # type: ignore[operator]
    if weight.shape[1] <= FEATURE_DIM_V5:
        raise ValueError("模型输入维度不含 v6 尾部")
    prefix = weight[:, :FEATURE_DIM_V5]
    pool1 = weight[:, FEATURE_DIM_V5 : FEATURE_DIM_V5 + POOL_CARD_TYPE_COUNT]
    pool2 = weight[
        :,
        FEATURE_DIM_V5
        + POOL_CARD_TYPE_COUNT : FEATURE_DIM_V5
        + 2 * POOL_CARD_TYPE_COUNT,
    ]
    selection = weight[:, FEATURE_DIM_V5 + 2 * POOL_CARD_TYPE_COUNT :]

    def describe(block: np.ndarray) -> dict[str, Any]:
        absolute = np.abs(block.astype(np.float64))
        return {
            "shape": list(block.shape),
            "non_zero_count": int(np.count_nonzero(block)),
            "total_count": int(block.size),
            "l2_norm": float(np.linalg.norm(block)),
            "mean_abs": float(absolute.mean()),
            "max_abs": float(absolute.max()),
        }

    prefix_description = describe(prefix)
    return {
        "prefix": prefix_description,
        "pool1_counts": describe(pool1),
        "pool2_counts": describe(pool2),
        "selection_order": describe(selection),
        "note": "仅说明新增输入列不是全零、梯度曾到达；不能证明有效使用或强化收益。",
    }
