#!/usr/bin/env python3
"""Builds the frozen P2-A confirm manifest from the completed final snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    confirmation = protocol["confirmation"]
    if not plan.get("confirmed_but_not_run"):
        raise SystemExit("P2-A计划缺少确认集未运行标记")
    if len(plan["final_candidates"]) != 16:
        raise SystemExit("P2-A必须有16个预定终态")
    run_names: dict[str, str] = {}
    for stage in plan["stages"]:
        for run in stage["runs"]:
            run_names[run["id"]] = run["name"]
    candidates = []
    for row in plan["final_candidates"]:
        path = Path(row["expected_path"])
        if not path.is_file():
            raise SystemExit(f"最终快照尚不存在：{path}")
        candidates.append(
            {
                "id": row["id"],
                "name": run_names[row["run_id"]],
                "path": str(path),
                "sha256": _sha256(path),
                "run_id": row["run_id"],
                "role": row["role"],
                "replicate": row["replicate"],
                "lineage": row["lineage"],
            }
        )
    founder = protocol["founders"][0]
    if founder["id"] != "L0":
        raise SystemExit("默认锚点必须来自L0祖先")
    manifest = {
        "protocol": confirmation["id"],
        "source_training_protocol": protocol["protocol"],
        "sealed_before_training": True,
        "opened_after_training_complete": True,
        "baseline": {
            "id": "default",
            "name": founder["name"],
            "path": founder["path"],
            "sha256": founder["sha256"],
        },
        "candidates": candidates,
        "opponents": confirmation["opponents"],
        "duel": {
            "players": confirmation["duel"]["players"],
            "events": confirmation["events"],
            "games_per_event": confirmation["duel"]["games_per_event"],
            "seed_prefix": confirmation["seed_prefix_duel"],
        },
        "mixed": {
            "players": confirmation["mixed"]["players"],
            "events": confirmation["events"],
            "games_per_cell": confirmation["mixed"]["games_per_cell"],
            "seed_prefix": confirmation["seed_prefix_mixed"],
        },
        "analysis_plan": {
            "primary_analysis": "T_G3 minus matched static S_G3 across 8 blocks, per coevolution P2-A protocol",
            "candidate_count": 16,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"saved {args.out}: candidates={len(candidates)} opponents={len(manifest['opponents'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
