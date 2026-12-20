#!/usr/bin/env python3
"""Resolves completed action-scoring checkpoints into the generic evaluator protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_action_scoring import (  # noqa: E402
    build_evaluation_protocol,
    load_preregistration,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--exp", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    exp = args.exp.resolve()
    protocol = load_preregistration(
        repo / "experiments" / "r1-action-scoring-pilot-v1.json"
    )
    trained = {}
    for candidate in protocol["candidates"]:
        path = exp / "runs" / candidate["run"] / candidate["checkpoint"]
        if not path.is_file():
            raise SystemExit(f"缺少训练后权重：{path}")
        trained[candidate["id"]] = {
            "path": str(path),
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
    evaluation = build_evaluation_protocol(protocol, trained, root=repo)
    (exp / "trained-models.json").write_text(
        json.dumps(trained, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (exp / "eval-protocol.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "trained": len(trained),
                "evaluation_candidates": len(evaluation["candidates"]),
                "protocol": evaluation["protocol"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
