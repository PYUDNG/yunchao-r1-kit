"""Pure planning and admission rules for the two-generation QD archive pilot."""

from __future__ import annotations

import math
from typing import Any, Sequence


def target_to_behavior(target: str) -> str:
    arm, replicate, lineage = target.split("-")
    if arm not in {"T", "S"}:
        raise ValueError(f"unexpected target {target}")
    return f"G3{arm}-{replicate}-{lineage}"


def behavior_to_quality_target(name: str) -> str:
    if not name.startswith("G3T-") and not name.startswith("G3S-"):
        raise ValueError(f"not an original P2 terminal: {name}")
    return name[2:]


def mean_gain(audit: dict[str, Any], target: str) -> float:
    q = audit["quality"]
    duel = q["duel"][target]["mean_paired_gain_vs_default"]
    mixed = q["mixed"][target]["mean_paired_gain_vs_default"]
    return (duel + mixed) / 2.0


def qualified(audit: dict[str, Any], target: str) -> bool:
    q = audit["quality"]
    return (
        q["duel"][target]["mean_paired_gain_vs_default"] > 0.0
        and q["mixed"][target]["mean_paired_gain_vs_default"] > 0.0
    )


def initial_archive(audit: dict[str, Any]) -> list[str]:
    targets = sorted(t for t in audit["quality"]["duel"] if t != "default")
    return [target_to_behavior(t) for t in targets if qualified(audit, t)]


def behavior_tv(
    behavior: dict[str, Any], left: str, right: str
) -> float:
    names = behavior["names"]
    matrix = behavior["matrix_tv"]
    try:
        i = names.index(left)
        j = names.index(right)
    except ValueError as error:
        raise ValueError(f"missing behavior row: {error}") from error
    return float(matrix[i][j])


def farthest_opponents(
    behavior: dict[str, Any],
    parent: str,
    archive: Sequence[str],
    count: int = 3,
) -> list[str]:
    others = [member for member in archive if member != parent]
    if len(others) < count:
        raise ValueError("archive too small for opponent selection")
    ranked = sorted(
        others,
        key=lambda member: (-behavior_tv(behavior, parent, member), member),
    )
    return ranked[:count]


def initial_slots(
    behavior: dict[str, Any], archive: Sequence[str], audit: dict[str, Any]
) -> list[dict[str, Any]]:
    """Pick one quality-qualified parent per original lineage.

    Within a lineage, the parent is the qualified archive member with the
    highest average of its already observed duel/mixed gain vs default. This is
    an exploratory development choice: the same P2-A confirmation rows were
    used by the audit and can never be a new independent confirmation.
    """

    slots = []
    for lineage in range(4):
        candidates = [
            member for member in archive if member.endswith(f"-L{lineage}")
        ]
        if not candidates:
            raise ValueError(f"no qualified parent for lineage {lineage}")
        parent = max(
            candidates,
            key=lambda member: (
                mean_gain(audit, behavior_to_quality_target(member)),
                member,
            ),
        )
        slots.append(
            {
                "slot": lineage,
                "parent": parent,
                "opponents": farthest_opponents(behavior, parent, archive),
            }
        )
    return slots


def min_tv_to_archive(
    behavior: dict[str, Any], child: str, archive: Sequence[str]
) -> float:
    return min(behavior_tv(behavior, child, member) for member in archive)


def decide_generation(
    behavior: dict[str, Any],
    archive_before: Sequence[str],
    slots_before: Sequence[dict[str, Any]],
    children: Sequence[dict[str, Any]],
    *,
    novelty_tv: float = 0.12,
) -> dict[str, Any]:
    """Apply the predeclared quality-and-novelty admission rule.

    ``children`` contain ``id``, ``parent``, ``duel_gain`` and ``mixed_gain``.
    Novelty is measured only against the archive at the start of this
    generation, so decisions do not depend on child ordering or on which other
    children happen to pass.
    """

    before = list(archive_before)
    decisions = []
    for child in children:
        nearest = min_tv_to_archive(behavior, child["id"], before)
        qualifies = child["duel_gain"] > 0.0 and child["mixed_gain"] > 0.0
        novel = nearest >= novelty_tv
        admitted = bool(qualifies and novel)
        decisions.append(
            {
                "id": child["id"],
                "parent": child["parent"],
                "duel_gain": child["duel_gain"],
                "mixed_gain": child["mixed_gain"],
                "min_tv_to_archive_before": nearest,
                "passes_quality_floor": qualifies,
                "passes_novelty": novel,
                "admitted": admitted,
            }
        )
    admitted_ids = {d["id"] for d in decisions if d["admitted"]}
    archive_after = before + [d["id"] for d in decisions if d["admitted"]]
    mapping = {d["parent"]: d for d in decisions}
    slots_after = []
    for slot in slots_before:
        parent = slot["parent"]
        child = mapping.get(parent)
        chosen = parent
        if child is not None and child["id"] in admitted_ids:
            chosen = child["id"]
        slots_after.append(
            {
                "slot": slot["slot"],
                "parent": chosen,
                "opponents": farthest_opponents(behavior, chosen, archive_after),
            }
        )
    return {
        "decisions": decisions,
        "archive_after": archive_after,
        "slots_after": slots_after,
        "admitted_count": len(admitted_ids),
    }


def assert_quality_gains_close(
    recomputed: dict[str, Any], frozen_summary: dict[str, Any], tolerance: float = 1e-12
) -> None:
    """Fail closed if raw-row gains disagree with the audited confirmation."""

    for target, comparison in frozen_summary["comparisons"].items():
        for mode in ("duel", "mixed"):
            expected = comparison[mode]["overall"]["mean_paired_gain"]
            actual = recomputed["quality"][mode][target]["mean_paired_gain_vs_default"]
            if not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0.0):
                raise ValueError(f"gain mismatch {target}/{mode}: {actual} != {expected}")
