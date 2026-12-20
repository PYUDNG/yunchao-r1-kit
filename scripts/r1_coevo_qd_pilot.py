#!/usr/bin/env python3
"""Create or advance the read-only bookkeeping for the QD archive pilot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_qd_pilot import (  # noqa: E402
    decide_generation,
    initial_archive,
    initial_slots,
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def local_weight(name: str) -> str:
    # G3T-r0-L0 -> treatment/r0/g3/L0/latest.pt; G3S likewise static.
    arm, replicate, lineage = name[2:].split("-")
    role = "treatment" if arm == "T" else "static"
    return (
        "checkpoints/r1/experiments/coevolution-p2a/runs/"
        f"{role}/{replicate}/g3/{lineage}/latest.pt"
    )


def init_manifest(args: argparse.Namespace) -> dict:
    audit = read(args.audit)
    behavior = read(args.behavior)
    frozen = read(args.frozen_summary)
    archive = initial_archive(audit)
    slots = initial_slots(behavior, archive, audit)
    by_name = dict(zip(behavior["names"], behavior["model_sha256"]))
    weights = {}
    for name in archive:
        weights[name] = {
            "local_path": local_weight(name),
            "sha256": by_name[name],
        }
    manifest = {
        "protocol": "r1-coevolution-qd-pilot-v1",
        "status": "preregistered_before_new_training",
        "purpose": "development-generation feasibility pilot; not promotion or sealed confirmation",
        "inputs": {
            "audit_summary": str(args.audit),
            "behavior": str(args.behavior),
            "frozen_summary": str(args.frozen_summary),
        },
        "initial_archive": archive,
        "initial_slots": slots,
        "novelty_tv_threshold": 0.12,
        "weights": weights,
        "rule": (
            "A child is admitted to the archive only if its paired gain vs default is >0 in "
            "both duel and mixed on the new development evaluation AND its frozen-exam TV "
            "to every archive member before this generation is at least 0.12. If admitted, "
            "it becomes the lineage-slot parent for the next generation; otherwise the "
            "previous parent is retained. Opponents for the next generation are the three "
            "farthest active-archive members from that slot parent."
        ),
    }
    assert len(set(by_name)) > 0
    return manifest


def decide(args: argparse.Namespace) -> dict:
    state = read(args.state)
    behavior = read(args.behavior)
    summary = read(args.summary)
    children = []
    for slot in state["slots_before"]:
        child_id = f"qd-g{args.generation}-s{slot['slot']}"
        comparison = summary["comparisons"][child_id]
        children.append(
            {
                "id": child_id,
                "parent": slot["parent"],
                "duel_gain": comparison["duel"]["overall"]["mean_paired_gain"],
                "mixed_gain": comparison["mixed"]["overall"]["mean_paired_gain"],
            }
        )
    result = decide_generation(
        behavior,
        state["archive_before"],
        state["slots_before"],
        children,
        novelty_tv=state.get("novelty_tv_threshold", 0.12),
    )
    out = {
        "protocol": "r1-coevolution-qd-pilot-v1",
        "generation": args.generation,
        "behavior": str(args.behavior),
        "evaluation_summary": str(args.summary),
        "novelty_tv_threshold": state.get("novelty_tv_threshold", 0.12),
        **result,
        "archive_before": state["archive_before"],
        "slots_before": state["slots_before"],
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--behavior", type=Path, required=True)
    p.add_argument("--frozen-summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--behavior", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--generation", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "init":
        manifest = init_manifest(args)
        write(args.out, manifest)
        print(json.dumps({"archive": len(manifest["initial_archive"]), "slots": manifest["initial_slots"]}, ensure_ascii=False))
    else:
        result = decide(args)
        write(args.out, result)
        print(json.dumps(result["decisions"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
