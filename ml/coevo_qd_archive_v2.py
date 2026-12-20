"""Archive rules and paired contrasts for the second coevolution QD pilot.

This protocol separates two operations that the first pilot conflated:

* a quality-qualified child in its parent's occupied behavior neighborhood can
  replace the incumbent of that lineage;
* a quality-qualified child at least ``novelty_tv`` away from every active
  representative is added as a new representative while its parent stays.

The six external opponents are an already-used development panel. Nothing here
is sealed confirmation or promotion evidence.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from .coevo_qd_pilot import behavior_tv, farthest_opponents
from .coevo_stress import _describe, _paired_game_rows, _read_task


PROTOCOL = "r1-coevolution-qd-archive-v2"
NOVELTY_TV_THRESHOLD = 0.12
SLOT_IDS = (0, 1)
GENERATIONS = 3
TRAINING_SEEDS = {
    1: {0: 20262501, 1: 20262502},
    2: {0: 20262601, 1: 20262602},
    3: {0: 20262701, 1: 20262702},
}


def initial_state(old_manifest: dict[str, Any]) -> dict[str, Any]:
    """Freeze the same twelve-member archive and the first two old slots."""

    archive = list(old_manifest["initial_archive"])
    slots_by_id = {int(row["slot"]): row for row in old_manifest["initial_slots"]}
    slots = []
    for slot in SLOT_IDS:
        old = slots_by_id[slot]
        if old["parent"] not in archive:
            raise ValueError(f"初始槽父代不在档案中：{slot}")
        slots.append(
            {
                "slot": slot,
                "lineage": slot,
                "parent": old["parent"],
                "parent_generation": 0,
                "opponents": list(old["opponents"]),
            }
        )
    return {
        "protocol": PROTOCOL,
        "generation_completed": 0,
        "archive": archive,
        "history": [],
        "slots": slots,
        "novelty_tv_threshold": NOVELTY_TV_THRESHOLD,
    }


def novelty_tv_threshold(state: dict[str, Any]) -> float:
    value = float(state.get("novelty_tv_threshold", NOVELTY_TV_THRESHOLD))
    if not math.isclose(value, NOVELTY_TV_THRESHOLD, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("本轮固定使用预登记的0.12新奇阈值")
    return value


def min_tv_to_archive(
    behavior: dict[str, Any], child: str, archive: Sequence[str]
) -> tuple[float, str]:
    """Returns the minimum TV and the deterministic nearest active member."""

    ranked = sorted(
        ((behavior_tv(behavior, child, member), member) for member in archive if member != child),
        key=lambda item: (item[0], item[1]),
    )
    if not ranked:
        raise ValueError("档案中没有可比较的其他代表")
    return ranked[0]


def quality_gate_fields(contrast: dict[str, Any]) -> dict[str, Any]:
    """Predeclared replacement/quality floor for a paired child-minus-incumbent contrast."""

    duel = contrast["duel"]["overall"]
    mixed = contrast["mixed"]["overall"]
    pooled = contrast["pooled"]
    both_domains_positive = (
        duel["mean_paired_gain"] > 0.0 and mixed["mean_paired_gain"] > 0.0
    )
    pooled_lower_positive = pooled["ci95_low"] > 0.0
    return {
        "duel_gain": duel["mean_paired_gain"],
        "duel_ci95": [duel["ci95_low"], duel["ci95_high"]],
        "mixed_gain": mixed["mean_paired_gain"],
        "mixed_ci95": [mixed["ci95_low"], mixed["ci95_high"]],
        "pooled_gain": pooled["mean_paired_gain"],
        "pooled_ci95": [pooled["ci95_low"], pooled["ci95_high"]],
        "passes_both_domain_positive": both_domains_positive,
        "passes_pooled_ci95_low_positive": pooled_lower_positive,
        "passes_quality_gate": bool(both_domains_positive and pooled_lower_positive),
    }


def decide_generation(
    behavior: dict[str, Any],
    state: dict[str, Any],
    children: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Apply the predeclared split elite-replacement / niche-addition rules.

    All novelty distances use the active archive at the start of this
    generation. Replacement only applies when the child's nearest active
    member is its own slot incumbent and the distance is below the unchanged
    0.12 new-niche threshold. A new niche is added alongside its parent and
    removes nobody. Other cases leave the archive unchanged.
    """

    threshold = novelty_tv_threshold(state)
    before = list(state["archive"])
    used_slots = {int(slot["slot"]): slot for slot in state["slots"]}
    archive_after = list(before)
    slots_after = [dict(slot) for slot in state["slots"]]
    slots_by_id = {int(slot["slot"]): slot for slot in slots_after}
    history = list(state.get("history", []))
    decisions: list[dict[str, Any]] = []
    seen: set[str] = set()

    for child in children:
        child_id = str(child["id"])
        slot_id = int(child["slot"])
        if child_id in seen or child_id in before:
            raise ValueError(f"重复或已活跃的子代：{child_id}")
        seen.add(child_id)
        if slot_id not in used_slots:
            raise ValueError(f"未知槽位：{slot_id}")
        parent = str(slots_by_id[slot_id]["parent"])
        if child["parent"] != parent:
            raise ValueError(f"子代父权与槽不符：{child_id}")
        nearest_tv, nearest = min_tv_to_archive(behavior, child_id, before)
        novel = nearest_tv >= threshold
        quality = quality_gate_fields(child["incumbent_contrast"])
        passes_quality = quality["passes_quality_gate"]
        action = "no_change"
        if passes_quality and novel:
            action = "add_niche"
        elif passes_quality and nearest == parent:
            action = "replace_elite"
        elif passes_quality:
            action = "no_change_near_other_representative"
        elif novel:
            action = "no_change_novel_but_quality_gate_failed"
        decision = {
            "id": child_id,
            "slot": slot_id,
            "parent": parent,
            "nearest_active": nearest,
            "min_tv_to_active_before": nearest_tv,
            "passes_novelty": novel,
            **quality,
            "action": action,
        }
        decisions.append(decision)
        if action == "replace_elite":
            index = archive_after.index(parent)
            archive_after[index] = child_id
            slots_by_id[slot_id]["parent"] = child_id
            slots_by_id[slot_id]["parent_generation"] = int(child["generation"])
            history.append(
                {
                    "id": parent,
                    "slot": slot_id,
                    "retired_after_generation": int(child["generation"]),
                    "reason": "replaced_by",
                    "replacement": child_id,
                }
            )
        elif action == "add_niche":
            archive_after.append(child_id)

    for slot in slots_after:
        if slot["parent"] not in archive_after:
            raise ValueError(f"槽父代不在更新后的档案中：{slot['parent']}")
        slot["opponents"] = farthest_opponents(
            behavior, slot["parent"], archive_after, count=3
        )
    return {
        "decisions": decisions,
        "archive_after": archive_after,
        "slots_after": slots_after,
        "history_after": history,
        "archive_before": before,
        "slots_before": [dict(slot) for slot in state["slots"]],
        "counts": {
            "replace_elite": sum(d["action"] == "replace_elite" for d in decisions),
            "add_niche": sum(d["action"] == "add_niche" for d in decisions),
            "quality_gate_passed": sum(d["passes_quality_gate"] for d in decisions),
            "novelty_passed": sum(d["passes_novelty"] for d in decisions),
        },
    }


def _target_paired_rows(
    protocol: dict[str, Any], out_dir: Any, target_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconstruct this target's paired gains vs the protocol's common baseline."""

    baseline_id = protocol["baseline"]["id"]
    duel: list[dict[str, Any]] = []
    for opponent in protocol["opponents"]:
        target_payload = _read_task(out_dir, f"duel__{target_id}__{opponent['id']}")
        baseline_payload = _read_task(
            out_dir, f"duel__{baseline_id}__{opponent['id']}"
        )
        duel.extend(
            _paired_game_rows(
                target_payload,
                baseline_payload,
                target_id=target_id,
                baseline_id=baseline_id,
            )
        )
    mixed: list[dict[str, Any]] = []
    for players in protocol["mixed"]["players"]:
        target_payload = _read_task(out_dir, f"mixed__{target_id}__p{players}")
        baseline_payload = _read_task(
            out_dir, f"mixed__{baseline_id}__p{players}"
        )
        mixed.extend(
            _paired_game_rows(
                target_payload,
                baseline_payload,
                target_id=target_id,
                baseline_id=baseline_id,
            )
        )
    return duel, mixed


def direct_contrast(
    protocol: dict[str, Any],
    out_dir: Any,
    *,
    candidate_id: str,
    reference_id: str,
    label: str = "incumbent_gate",
) -> dict[str, Any]:
    """Paired candidate-minus-reference contrast through their common baseline.

    Both candidates were evaluated against the same default on identical
    seeds, target seats, and opponent seats. Subtracting their paired gains
    cancels the default score and therefore yields a paired benchmark-score
    difference, not a literal same-table zero-sum match.
    """

    candidate_duel, candidate_mixed = _target_paired_rows(protocol, out_dir, candidate_id)
    reference_duel, reference_mixed = _target_paired_rows(protocol, out_dir, reference_id)
    if len(candidate_duel) != len(reference_duel) or len(candidate_mixed) != len(reference_mixed):
        raise ValueError("候选与参照的逐局记录数量不一致")

    def difference(
        left: list[dict[str, Any]], right: list[dict[str, Any]]
    ) -> list[tuple[dict[str, Any], float]]:
        result: list[tuple[dict[str, Any], float]] = []
        for first, second in zip(left, right):
            for field in ("seed", "event", "players", "target_seat", "repeat_index"):
                if first[field] != second[field]:
                    raise ValueError(f"候选与参照未按同一对局配对：{field}")
            if first["seed"].split("-", 3)[-1] != second["seed"].split("-", 3)[-1]:
                raise ValueError("候选与参照种子字符串不一致")
            result.append(
                (
                    first,
                    float(first["paired_gain"] - second["paired_gain"]),
                )
            )
        return result

    duel_rows = difference(candidate_duel, reference_duel)
    mixed_rows = difference(candidate_mixed, reference_mixed)
    by_opponent = []
    for opponent in protocol["opponents"]:
        values = [
            value for row, value in duel_rows if row["seat_model_ids"].count(opponent["id"]) > 0
        ]
        by_opponent.append(
            {"opponent_id": opponent["id"], **_describe(values)}
        )
    by_players = []
    for players in protocol["mixed"]["players"]:
        values = [value for row, value in mixed_rows if int(row["players"]) == int(players)]
        by_players.append({"players": int(players), **_describe(values)})
    pooled = [value for _, value in duel_rows] + [value for _, value in mixed_rows]
    return {
        "candidate_id": candidate_id,
        "reference_id": reference_id,
        "label": label,
        "duel": {
            "overall": _describe([value for _, value in duel_rows]),
            "by_opponent": by_opponent,
        },
        "mixed": {
            "overall": _describe([value for _, value in mixed_rows]),
            "by_players": by_players,
        },
        "pooled": _describe(pooled),
        "contrast": "candidate paired gain vs common default minus reference paired gain vs common default",
    }
