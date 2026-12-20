#!/usr/bin/env python3
"""Freeze, analyze, and advance the pre-registered split-rule archive pilot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_qd_archive_v2 import (  # noqa: E402
    GENERATIONS,
    NOVELTY_TV_THRESHOLD,
    PROTOCOL,
    SLOT_IDS,
    TRAINING_SEEDS,
    decide_generation,
    direct_contrast,
    initial_state,
)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def init_manifest(args: argparse.Namespace) -> dict[str, Any]:
    old = read(args.old_manifest)
    state = initial_state(old)
    if len(state["archive"]) != 12 or len(state["slots"]) != 2:
        raise ValueError("v2预先指定沿用12只原档案和原槽0/1")
    return {
        "protocol": PROTOCOL,
        "status": "preregistered_before_new_training",
        "purpose": (
            "three-generation mechanism pilot separating same-niche elite replacement "
            "from new-niche addition; development only, never promotion or sealed confirmation"
        ),
        "built_from": {
            "manifest": str(args.old_manifest),
            "note": "same twelve-member archive, same k16 fingerprint, same 0.12 new-niche threshold",
        },
        "generations": GENERATIONS,
        "slot_ids": list(SLOT_IDS),
        "training_seeds": {
            str(generation): {str(slot): seed for slot, seed in seeds.items()}
            for generation, seeds in TRAINING_SEEDS.items()
        },
        "novelty_tv_threshold": NOVELTY_TV_THRESHOLD,
        "training_budget_per_child": {
            "iterations": 24,
            "games_per_iteration": 48,
            "games": 1152,
            "restore_parent_adam": True,
            "other_recipe": "unchanged from r1-coevolution-qd-pilot-v1",
        },
        "evaluation": {
            "status": "development_only_fixed_six_reused_external_opponents",
            "per_generation_targets": "two children + their incumbents + original founders, deduplicated",
            "per_target_opponents": 6,
            "duel_games_per_event": 100,
            "mixed_games_per_cell": 60,
            "domains": "1v1 all nine events and 3-8 players mixed all nine events",
            "seed_prefix": "qd-archive-v2-g{generation}-",
        },
        "quality_gate": {
            "contrast": (
                "child minus its same-generation slot incumbent, using each model's paired "
                "gain vs the shared default on identical seeds/opponent seats; common "
                "default cancels to the benchmark-score difference"
            ),
            "rule": (
                "paired mean >0 in both duel and mixed AND pooled-across-domains two-sided "
                "nominal 95% normal CI lower bound >0; unadjusted development gate"
            ),
        },
        "decision_rule": {
            "replace_elite": (
                "pass quality gate, nearest active member is its own slot parent, and "
                "minimum active-archive TV <0.12: child replaces that incumbent; old "
                "incumbent moves to history and becomes the next-generation parent"
            ),
            "add_niche": (
                "pass quality gate and minimum active-archive TV >=0.12: append child as "
                "new representative, keep its parent and every existing representative; "
                "new niche does not create an extra training slot in this fixed-budget pilot"
            ),
            "no_change": (
                "otherwise no replacement or addition; quality-passing child near another "
                "representative is not reassigned to a different slot"
            ),
            "novelty_reference_set": "active archive at start of the generation, before child decisions",
            "stop": "exactly three generations and two slots; no extra seed/generation/threshold change",
        },
        "initial_state": state,
        "initial_weights": old["weights"],
    }


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    protocol = read(args.protocol)
    pairs = read(args.pairs)
    contrasts = [
        direct_contrast(
            protocol,
            args.out_dir,
            candidate_id=pair["candidate"],
            reference_id=pair["reference"],
            label=pair.get("label", "incumbent_gate"),
        )
        for pair in pairs
    ]
    return {
        "protocol": PROTOCOL,
        "evaluation_protocol_file": str(args.protocol),
        "out_dir": str(args.out_dir),
        "contrasts": contrasts,
        "note": "development paired contrasts; nominal intervals unadjusted and not sealed confirmation",
    }


def decide(args: argparse.Namespace) -> dict[str, Any]:
    state = read(args.state)
    behavior = read(args.behavior)
    analysis = read(args.analysis)
    incumbent_contrasts = {
        row["candidate_id"]: row
        for row in analysis["contrasts"]
        if row.get("label") == "incumbent_gate"
    }
    children = []
    for slot in state["slots"]:
        child_id = f"qd2-g{args.generation}-s{slot['slot']}"
        contrast = incumbent_contrasts.get(child_id)
        if contrast is None:
            raise ValueError(f"缺少子代与现役精英的分析：{child_id}")
        if contrast["reference_id"] != slot["parent"]:
            raise ValueError(f"分析参照不是本槽现役精英：{child_id}")
        children.append(
            {
                "id": child_id,
                "slot": int(slot["slot"]),
                "parent": slot["parent"],
                "generation": args.generation,
                "incumbent_contrast": contrast,
            }
        )
    result = decide_generation(behavior, state, children)
    state_after = {
        "protocol": PROTOCOL,
        "generation_completed": args.generation,
        "archive": result["archive_after"],
        "history": result["history_after"],
        "slots": result["slots_after"],
        "novelty_tv_threshold": state.get(
            "novelty_tv_threshold", NOVELTY_TV_THRESHOLD
        ),
    }
    return {
        "protocol": PROTOCOL,
        "generation": args.generation,
        "behavior": str(args.behavior),
        "analysis_file": str(args.analysis),
        **result,
        "state_after": state_after,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--old-manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--behavior", type=Path, required=True)
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--generation", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "init":
        result = init_manifest(args)
        write(args.out, result)
    elif args.command == "analyze":
        result = analyze(args)
        write(args.out, result)
    else:
        result = decide(args)
        write(args.out, result)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
