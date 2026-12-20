"""Analysis for ADR-071's four-block from-scratch v6-versus-v5 comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .games import ALL_EVENTS
from .pooled_duel import extract_games, validate_screen

BOOTSTRAP_SEED = 20261233
BOOTSTRAP_SAMPLES = 1000

BLOCK_LABELS = ("s1-eval1", "s1-eval2", "s2-eval1", "s2-eval2")
TRAINING_SEEDS = ("s1", "s2")
EVALUATION_SEEDS = {
    "s1-eval1": "r1k-headtohead-s1-eval1-v1",
    "s1-eval2": "r1k-headtohead-s1-eval2-v1",
    "s2-eval1": "r1k-headtohead-s2-eval1-v1",
    "s2-eval2": "r1k-headtohead-s2-eval2-v1",
}


@dataclass(frozen=True)
class TrainingSeedExpectation:
    candidate_sha256: str
    incumbent_sha256: str
    candidate_fragment: str
    incumbent_fragment: str


EXPECTED = {
    "s1": TrainingSeedExpectation(
        candidate_sha256="d9e3c3b839dfaaebda533c92dbc03c4767f9d4b7a188f34bffc37f2cd69d4e20",
        incumbent_sha256="06eb5a84124d3d8c927a78b500d05a1909727ae839f48b944e0a3455d651d06b",
        candidate_fragment="r1k-fromzero-v6-s1/latest.pt",
        incumbent_fragment="r1k-fromzero-v5-s1/latest.pt",
    ),
    "s2": TrainingSeedExpectation(
        candidate_sha256="8f8cd360ffae941cce827ceec372bc46eb24bc8edba672282e306191795fd62e",
        incumbent_sha256="8ada250cbfbc0dc19dff6e5a343b1d29ff80dcb46ffad3cfe399c309ed073878",
        candidate_fragment="r1k-fromzero-v6-s2/latest.pt",
        incumbent_fragment="r1k-fromzero-v5-s2/latest.pt",
    ),
}


def block_training_seed(label: str) -> str:
    return label.split("-", 1)[0]


def validate_block(summary: dict[str, Any], label: str) -> None:
    """Checks one ADR-071 block against its pre-registered identity and shape."""
    if label not in EVALUATION_SEEDS:
        raise ValueError(f"未知评测块 {label}")
    expected = EXPECTED[block_training_seed(label)]
    if summary.get("seed") != EVALUATION_SEEDS[label]:
        raise ValueError(f"{label}: 评估种子不符")
    if int(summary.get("games_per_cell", 0)) != 60:
        raise ValueError(f"{label}: games_per_cell 必须为 60")
    if int(summary.get("candidate_seats", 0)) != 1:
        raise ValueError(f"{label}: candidate_seats 必须为 1")
    candidate = str(summary.get("candidate", "")).replace("\\", "/")
    incumbent = str(summary.get("incumbent", "")).replace("\\", "/")
    if not candidate.endswith(expected.candidate_fragment):
        raise ValueError(f"{label}: candidate 路径不符")
    if not incumbent.endswith(expected.incumbent_fragment):
        raise ValueError(f"{label}: incumbent 路径不符")
    validate_screen(summary, games_per_cell=60)
    if len(summary.get("cells", [])) != 63:
        raise ValueError(f"{label}: cells 列表不是 63 个")
    for cell in summary["results"]:
        if int(cell.get("candidate_seats", 0)) != 1:
            raise ValueError(f"{label}: 单元候选座位数不符")
        if len(cell["per_game"]) != 60:
            raise ValueError(f"{label}: 单元逐局记录不是 60 条")


def _aggregate(parts: list[dict[str, np.ndarray]]) -> dict[str, float | int]:
    candidate = np.concatenate([part["candidate"] for part in parts])
    gap = np.concatenate([part["gap"] for part in parts])
    return {
        "games": int(len(candidate)),
        "candidate_mean_normalized_score": float(candidate.mean()),
        "mean_normalized_gap": float(gap.mean()),
        "candidate_first_rate": float(
            np.concatenate([part["first"] for part in parts]).mean()
        ),
        "candidate_average_place": float(
            np.concatenate([part["place"] for part in parts]).mean()
        ),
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


def _summary(
    arrays: list[dict[str, np.ndarray]],
    masks: list[np.ndarray],
    indices: list[np.ndarray],
) -> dict[str, Any]:
    selected = [
        {key: value[mask] for key, value in part.items()}
        for part, mask in zip(arrays, masks)
    ]
    result: dict[str, Any] = _aggregate(selected)
    boot = _bootstrap_mean([part["candidate"] for part in arrays], masks, indices)
    result["candidate_normalized_ci95_low"] = float(np.percentile(boot, 2.5))
    result["candidate_normalized_ci95_high"] = float(np.percentile(boot, 97.5))
    return result


def analyze_blocks(
    blocks: list[dict[str, Any]],
    *,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Pools the four fixed blocks and applies ADR-071's research criteria."""
    if tuple(block.get("label") for block in blocks) != BLOCK_LABELS:
        raise ValueError("必须恰好按预定顺序提供四个评测块")
    for block in blocks:
        label = str(block["label"])
        seed_label = block_training_seed(label)
        validate_block(block["summary"], label)
        if block.get("training_seed", seed_label) != seed_label:
            raise ValueError(f"{label}: training_seed 不符")
        if int(block.get("eval_replicate", 0)) not in (1, 2):
            raise ValueError(f"{label}: eval_replicate 不符")
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples 必须为正数")
    arrays = [extract_games(block["summary"]) for block in blocks]
    rng = np.random.default_rng(int(bootstrap_seed))
    indices = [
        rng.integers(
            0,
            len(part["candidate"]),
            size=(int(bootstrap_samples), len(part["candidate"])),
        )
        for part in arrays
    ]
    all_mask = [np.ones(len(part["candidate"]), dtype=bool) for part in arrays]
    pooled = _summary(arrays, all_mask, indices)

    blocks_out = []
    for block, part in zip(blocks, arrays):
        blocks_out.append(
            {
                "label": block["label"],
                "training_seed": block_training_seed(str(block["label"])),
                "evaluation_seed": EVALUATION_SEEDS[str(block["label"])],
                **_aggregate([part]),
            }
        )

    per_training_seed = []
    for training_seed in TRAINING_SEEDS:
        mask = [
            np.full(len(part["candidate"]), block_training_seed(str(block["label"])) == training_seed)
            for block, part in zip(blocks, arrays)
        ]
        per_training_seed.append(
            {
                "training_seed": training_seed,
                **_summary(arrays, mask, indices),
            }
        )

    by_players = []
    for players in range(2, 9):
        mask = [part["players"] == players for part in arrays]
        by_players.append({"players": players, **_summary(arrays, mask, indices)})
    by_event = []
    for event in ALL_EVENTS:
        mask = [part["event"] == event for part in arrays]
        by_event.append({"event": event, **_summary(arrays, mask, indices)})

    checks = {
        "pooled_ci95_low_gt_zero": pooled["candidate_normalized_ci95_low"] > 0,
        "both_training_seed_point_means_positive": all(
            row["candidate_mean_normalized_score"] > 0 for row in per_training_seed
        ),
        "all_16_marginal_ci95_high_ge_minus5": all(
            row["candidate_normalized_ci95_high"] >= -5
            for row in by_players + by_event
        ),
    }
    if all(checks.values()):
        decision = "supported"
    elif pooled["candidate_normalized_ci95_low"] > 0:
        decision = "mixed_evidence"
    elif pooled["candidate_normalized_ci95_high"] < 0:
        decision = "v6_worse"
    else:
        decision = "uncertain"
    return {
        "protocol": "ADR-071 R1-K four-block from-scratch v6-versus-v5",
        "primary_metric": "candidate v6 normalized rank score = rank_score/(players-1)",
        "bootstrap": {
            "unit": "whole game",
            "samples": int(bootstrap_samples),
            "seed": int(bootstrap_seed),
            "stratification": "training seed x evaluation replicate (4 equal blocks)",
        },
        "expected_weights": {
            seed: {
                "candidate_v6_sha256": item.candidate_sha256,
                "incumbent_v5_sha256": item.incumbent_sha256,
            }
            for seed, item in EXPECTED.items()
        },
        "blocks": blocks_out,
        "per_training_seed": per_training_seed,
        "pooled": pooled,
        "by_players": by_players,
        "by_event": by_event,
        "gate": {
            "all_pass": all(checks.values()),
            "checks": checks,
        },
        "decision": decision,
    }
