#!/usr/bin/env python3
"""Pools the four pre-registered R1-K v6-versus-v5 evaluation blocks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.r1k_analysis import (  # noqa: E402
    BLOCK_LABELS,
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    EXPECTED,
    analyze_blocks,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=ROOT / "checkpoints" / "r1" / "experiments" / "r1k-evaluation",
    )
    parser.add_argument(
        "--weights-root",
        type=Path,
        default=ROOT / "checkpoints" / "r1" / "experiments",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="默认写到 --eval-root/r1k-pooled.json",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    output = args.out or args.eval_root / "r1k-pooled.json"
    blocks = []
    for label in BLOCK_LABELS:
        training_seed = label.split("-", 1)[0]
        eval_replicate = int(label.rsplit("eval", 1)[1])
        path = args.eval_root / label / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        blocks.append(
            {
                "label": label,
                "training_seed": training_seed,
                "eval_replicate": eval_replicate,
                "summary": summary,
                "summary_sha256": sha256(path),
            }
        )
    weight_hashes: dict[str, dict[str, str]] = {}
    for seed, expected in EXPECTED.items():
        candidate_path = args.weights_root / f"r1k-fromzero-v6-{seed}" / "latest.pt"
        incumbent_path = args.weights_root / f"r1k-fromzero-v5-{seed}" / "latest.pt"
        candidate_hash = sha256(candidate_path)
        incumbent_hash = sha256(incumbent_path)
        if candidate_hash != expected.candidate_sha256:
            raise ValueError(f"{seed}: v6 权重哈希不符")
        if incumbent_hash != expected.incumbent_sha256:
            raise ValueError(f"{seed}: v5 权重哈希不符")
        weight_hashes[seed] = {
            "v6": candidate_hash,
            "v5": incumbent_hash,
        }
    result = analyze_blocks(
        blocks,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    result["weight_sha256"] = weight_hashes
    result["block_summary_sha256"] = {
        block["label"]: block["summary_sha256"] for block in blocks
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["gate"], ensure_ascii=False))
    print(
        "pooled v6 mean={:.3f} CI=[{:.3f},{:.3f}] decision={}".format(
            result["pooled"]["candidate_mean_normalized_score"],
            result["pooled"]["candidate_normalized_ci95_low"],
            result["pooled"]["candidate_normalized_ci95_high"],
            result["decision"],
        )
    )
    for row in result["per_training_seed"]:
        print(
            "{} mean={:.3f} CI=[{:.3f},{:.3f}]".format(
                row["training_seed"],
                row["candidate_mean_normalized_score"],
                row["candidate_normalized_ci95_low"],
                row["candidate_normalized_ci95_high"],
            )
        )
    print("by players:")
    for row in result["by_players"]:
        print(
            "  p{}: {:.3f} CI=[{:.3f},{:.3f}]".format(
                row["players"],
                row["candidate_mean_normalized_score"],
                row["candidate_normalized_ci95_low"],
                row["candidate_normalized_ci95_high"],
            )
        )
    print("by event:")
    for row in result["by_event"]:
        print(
            "  {}: {:.3f} CI=[{:.3f},{:.3f}]".format(
                row["event"],
                row["candidate_mean_normalized_score"],
                row["candidate_normalized_ci95_low"],
                row["candidate_normalized_ci95_high"],
            )
        )
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
