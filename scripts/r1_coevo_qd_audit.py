#!/usr/bin/env python3
"""Build the preregistered read-only quality/diversity audit for P2-A."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_qd_audit import (  # noqa: E402
    behavior_diversity,
    group_profile_summary,
    quality_table,
    two_way_profiles,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(tasks_dir: Path) -> dict[str, dict[str, list[dict]]]:
    result: dict[str, dict[str, list[dict]]] = {"duel": {}, "mixed": {}}
    for path in sorted(tasks_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        task = data["task"]
        mode = task["mode"]
        if mode not in result:
            raise ValueError(f"unexpected mode: {mode}")
        result[mode].setdefault(task["target_id"], []).extend(data["rows"])
    return result


def cells_from_rows(
    rows: list[dict], names: list[str], mode: str
) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for target in names:
        by_stratum: dict[str, list[float]] = {}
        for row in rows[target]:
            if mode == "duel":
                opponent = row["seat_model_ids"][1 - int(row["target_seat"])]
            else:
                opponent = str(row["players"])
            by_stratum.setdefault(opponent, []).append(float(row["target_normalized_score"]))
        out[target] = by_stratum
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--evidence",
        type=Path,
        default=ROOT / "checkpoints/r1/experiments/coevolution-p2a",
    )
    parser.add_argument(
        "--behavior",
        type=Path,
        default=ROOT / "checkpoints/r1/diagnostics/coevolution-qd-audit-v1/behavior.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "checkpoints/r1/diagnostics/coevolution-qd-audit-v1/audit-summary.json",
    )
    args = parser.parse_args()

    evidence = args.evidence
    manifest = json.loads((evidence / "confirm-v1.json").read_text(encoding="utf-8"))
    candidates = [c["id"] for c in manifest["candidates"]]
    default_id = manifest["baseline"]["id"]
    all_targets = [default_id] + candidates
    tasks_dir = evidence / "confirm-v1/tasks"
    raw = load_rows(tasks_dir)
    if len(raw["duel"]) != 17 or len(raw["mixed"]) != 17:
        raise SystemExit("expected 17 targets in each confirmation mode")

    out: dict = {
        "protocol": "r1-coevolution-qd-audit-v1",
        "scope": "read-only secondary analysis of P2-A; not a new confirmation or eligibility decision",
        "inputs": {
            "confirm_manifest_sha256": sha256_file(evidence / "confirm-v1.json"),
            "confirm_summary_sha256": sha256_file(evidence / "confirm-v1/summary.json"),
            "confirmation_tasks": {
                "files": len(list(tasks_dir.glob("*.json"))),
                "rows": sum(len(v) for d in raw.values() for v in d.values()),
            },
        },
        "quality": {},
        "profiles": {},
    }
    for mode in ("duel", "mixed"):
        targets = all_targets
        quality = quality_table(raw[mode], default_id, targets, mode)
        cells = cells_from_rows(raw[mode], targets, mode)
        strata = (
            sorted(cells[targets[0]] )
            if mode == "duel"
            else [str(x) for x in sorted(int(k) for k in cells[targets[0]])]
        )
        profile = two_way_profiles(cells, targets, strata)
        groups: dict = {}
        for r in (0, 1):
            for arm in ("T", "S"):
                group = [f"{arm}-r{r}-L{l}" for l in range(4)]
                groups[f"{arm}-r{r}"] = group_profile_summary(profile, group)
        out["quality"][mode] = quality
        out["profiles"][mode] = {
            "description": "target x six-stratum mean score; double-centered interaction removes target general level and shared stratum difficulty",
            "profile": profile,
            "groups": groups,
        }

    if args.behavior.exists():
        behavior = json.loads(args.behavior.read_text(encoding="utf-8"))
        out["inputs"]["behavior_sha256"] = sha256_file(args.behavior)
        out["behavior"] = behavior_diversity(behavior)
    else:
        out["behavior"] = {"status": "missing", "expected": str(args.behavior)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output}")
    for mode in ("duel", "mixed"):
        print(f"\n{mode} quality (T/S finals only)")
        for target in candidates:
            q = out["quality"][mode][target]
            print(
                target,
                "score",
                round(q["mean_score"], 3),
                "gain_vs_default",
                round(q["mean_paired_gain_vs_default"], 3),
            )
        print(f"{mode} group profiles:")
        for name, group in out["profiles"][mode]["groups"].items():
            print(
                name,
                "mean_score", round(group["mean_score"], 3),
                "interaction_rms", round(group["mean_interaction_rms"], 3),
                "pair_dist", round(group["mean_pair_centered_distance"], 3),
                "pair_corr", round(group["mean_pair_correlation"], 3),
            )
    if "groups" in out["behavior"]:
        print("\nbehavior groups:")
        for name, group in out["behavior"]["groups"].items():
            print(name, {k: round(v, 5) if isinstance(v, float) else v for k, v in group["summary"].items()})
        print("movement T-S:", json.dumps(out["behavior"]["movement_comparisons"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
