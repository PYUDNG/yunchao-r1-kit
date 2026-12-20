"""Pre-registered pooling of two independent R1-J seed screens."""

from __future__ import annotations

from typing import Any

import numpy as np

from .games import ALL_EVENTS

BOOTSTRAP_SEED = 20261218
BOOTSTRAP_SAMPLES = 1000


def extract_games(screen: dict[str, Any]) -> dict[str, np.ndarray]:
    """Flattens the retained per-game records of one 63-cell screen."""
    rows: list[dict[str, Any]] = []
    for cell in screen["results"]:
        if int(cell["games"]) != len(cell["per_game"]):
            raise ValueError("cell games 与 per_game 数量不一致")
        for game in cell["per_game"]:
            candidate = float(game["candidate_normalized_score"])
            incumbent = float(game["incumbent_normalized_score"])
            rows.append(
                {
                    "players": int(cell["players"]),
                    "event": str(cell["event"]),
                    "candidate": candidate,
                    "incumbent": incumbent,
                    "gap": candidate - incumbent,
                    "first": float(game["candidate_first"]),
                    "place": float(game["candidate_place"]),
                    "rank_score": float(game["candidate_rank_score"]),
                }
            )
    return {
        "players": np.asarray([row["players"] for row in rows], dtype=np.int8),
        "event": np.asarray([row["event"] for row in rows], dtype="<U16"),
        "candidate": np.asarray([row["candidate"] for row in rows], dtype=np.float64),
        "incumbent": np.asarray([row["incumbent"] for row in rows], dtype=np.float64),
        "gap": np.asarray([row["gap"] for row in rows], dtype=np.float64),
        "first": np.asarray([row["first"] for row in rows], dtype=np.float64),
        "place": np.asarray([row["place"] for row in rows], dtype=np.float64),
        "rank_score": np.asarray([row["rank_score"] for row in rows], dtype=np.float64),
    }


def validate_screen(
    screen: dict[str, Any], *, games_per_cell: int = 60
) -> None:
    if len(screen.get("results", [])) != 63:
        raise ValueError("screen 必须恰好有 63 个人数×事件单元")
    if int(screen.get("games_per_cell", 0)) != games_per_cell:
        raise ValueError(f"R1-J 必须每单元 {games_per_cell} 局")
    if sum(int(cell["games"]) for cell in screen["results"]) != 63 * games_per_cell:
        raise ValueError(f"R1-J 总局数必须为 {63 * games_per_cell}")
    if int(screen.get("candidate_seats", 0)) != 1:
        raise ValueError("R1-J screen 必须候选 1 座位")
    cells = {(int(cell["players"]), str(cell["event"])) for cell in screen["results"]}
    expected = {(players, event) for players in range(2, 9) for event in ALL_EVENTS}
    if cells != expected:
        raise ValueError("screen 的 63 个单元不完整或含重复")


def _aggregate_vectors(
    selected: list[dict[str, np.ndarray]],
) -> dict[str, float | int | None]:
    candidate = np.concatenate([part["candidate"] for part in selected])
    gap = np.concatenate([part["gap"] for part in selected])
    return {
        "games": int(len(candidate)),
        "candidate_mean_normalized_score": float(candidate.mean()),
        "candidate_normalized_std": float(candidate.std(ddof=1)) if len(candidate) > 1 else 0.0,
        "candidate_mean_rank_score": float(
            np.concatenate([part["rank_score"] for part in selected]).mean()
        ),
        "candidate_first_rate": float(
            np.concatenate([part["first"] for part in selected]).mean()
        ),
        "candidate_average_place": float(
            np.concatenate([part["place"] for part in selected]).mean()
        ),
        "incumbent_mean_normalized_score": float(
            np.concatenate([part["incumbent"] for part in selected]).mean()
        ),
        "mean_normalized_gap": float(gap.mean()),
    }


def _bootstrap_mean(
    values: list[np.ndarray],
    masks: list[np.ndarray],
    indices: list[np.ndarray],
) -> np.ndarray:
    total_sum = np.zeros(indices[0].shape[0], dtype=np.float64)
    total_count = np.zeros(indices[0].shape[0], dtype=np.float64)
    for value, mask, index in zip(values, masks, indices):
        selected = np.where(mask, value, 0.0)[index].sum(axis=1)
        total_sum += selected
        total_count += mask.astype(np.float64)[index].sum(axis=1)
    return total_sum / total_count


def _group_summary(
    arrays: list[dict[str, np.ndarray]],
    masks: list[np.ndarray],
    indices: list[np.ndarray],
) -> dict[str, float | int | list[float]]:
    selected = [
        {key: value[mask] for key, value in part.items() if isinstance(value, np.ndarray)}
        for part, mask in zip(arrays, masks)
    ]
    result: dict[str, float | int | list[float]] = _aggregate_vectors(selected)
    candidate_boot = _bootstrap_mean(
        [part["candidate"] for part in arrays], masks, indices
    )
    gap_boot = _bootstrap_mean([part["gap"] for part in arrays], masks, indices)
    result["candidate_normalized_ci95_low"] = float(
        np.percentile(candidate_boot, 2.5)
    )
    result["candidate_normalized_ci95_high"] = float(
        np.percentile(candidate_boot, 97.5)
    )
    result["gap_ci95_low"] = float(np.percentile(gap_boot, 2.5))
    result["gap_ci95_high"] = float(np.percentile(gap_boot, 97.5))
    return result


def pool_screen(
    screens: list[dict[str, Any]],
    *,
    labels: list[str] | None = None,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    confirm: bool = False,
) -> dict[str, Any]:
    """Pools two completed screens and applies ADR-067's pre-registered gate."""
    if len(screens) != 2:
        raise ValueError("R1-J 主分析必须恰好合并两个训练种子的 screen")
    games_per_cell = 120 if confirm else 60
    for screen in screens:
        validate_screen(screen, games_per_cell=games_per_cell)
    arrays = [extract_games(screen) for screen in screens]
    if labels is None:
        labels = [f"seed-{index + 1}" for index in range(2)]
    if len(labels) != 2:
        raise ValueError("labels 必须为两个")
    rng = np.random.default_rng(int(bootstrap_seed))
    indices = [
        rng.integers(0, len(part["candidate"]), size=(int(bootstrap_samples), len(part["candidate"])))
        for part in arrays
    ]
    all_mask = [np.ones(len(part["candidate"]), dtype=bool) for part in arrays]
    pooled = _group_summary(arrays, all_mask, indices)
    none_mask = [part["event"] == "none" for part in arrays]
    events_mask = [part["event"] != "none" for part in arrays]
    aggregate_none = _group_summary(arrays, none_mask, indices)
    aggregate_events = _group_summary(arrays, events_mask, indices)

    by_players = []
    for players in range(2, 9):
        masks = [part["players"] == players for part in arrays]
        by_players.append(
            {
                "players": players,
                **_group_summary(arrays, masks, indices),
            }
        )
    by_event = []
    for event in ALL_EVENTS:
        masks = [part["event"] == event for part in arrays]
        by_event.append(
            {
                "event": event,
                **_group_summary(arrays, masks, indices),
            }
        )
    per_seed = []
    for label, screen, part in zip(labels, screens, arrays):
        aggregate = _aggregate_vectors([part])
        per_seed.append(
            {
                "label": label,
                "evaluation_seed": screen["seed"],
                "games": aggregate["games"],
                "candidate_mean_normalized_score": aggregate[
                    "candidate_mean_normalized_score"
                ],
                "mean_normalized_gap": aggregate["mean_normalized_gap"],
            }
        )
    all_marginal = list(by_players) + list(by_event)
    checks = {
        "pooled_overall_ci_low_gt_zero": pooled["candidate_normalized_ci95_low"] > 0,
        "both_training_seed_point_means_positive": all(
            row["candidate_mean_normalized_score"] > 0 for row in per_seed
        ),
        "all_16_marginal_ci_high_ge_minus5": all(
            row["candidate_normalized_ci95_high"] >= -5 for row in all_marginal
        ),
    }
    if confirm:
        checks["pooled_none_ci_low_gt_zero"] = (
            aggregate_none["candidate_normalized_ci95_low"] > 0
        )
        checks["pooled_events_ci_low_gt_zero"] = (
            aggregate_events["candidate_normalized_ci95_low"] > 0
        )
    return {
        "protocol": (
            "ADR-067 pooled two-training-seed R1-J confirmation"
            if confirm
            else "ADR-067 pooled two-training-seed R1-J screen"
        ),
        "bootstrap": {
            "unit": "game",
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "stratification": "training seed",
        },
        "pooled": {
            "aggregate": pooled,
            "aggregate_none": aggregate_none,
            "aggregate_events": aggregate_events,
            "by_players": by_players,
            "by_event": by_event,
        },
        "per_seed": per_seed,
        "gate": {"passes": all(checks.values()), "checks": checks},
    }
