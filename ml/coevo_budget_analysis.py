"""Predeclared development analysis for the completed budget pilot."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .coevo_budget_pilot import BUDGET_PROTOCOL
from .coevo_generation_trace import _delta_rows


DOMAINS = ("pooled", "duel", "mixed")
BASE_CONTRASTS = {
    "wide24_minus_base24": ("wide24", "baseline24"),
    "long96_minus_base24": ("long96", "baseline24"),
    "wide24_minus_long96": ("wide24", "long96"),
}


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2 or not np.isfinite(array).all():
        raise ValueError("统计量需要至少两条有限记录")
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    standard_error = sd / math.sqrt(len(array))
    return {
        "n": int(len(array)),
        "mean": mean,
        "sd": sd,
        "standard_error": standard_error,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
    }


def _subtract(left: dict[str, list[float]], right: dict[str, list[float]]) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for domain in DOMAINS:
        if len(left[domain]) != len(right[domain]):
            raise ValueError(f"{domain} 配对行数不一致")
        result[domain] = [
            float(a - b) for a, b in zip(left[domain], right[domain])
        ]
    return result


def analyze_budget_protocol(
    protocol: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    if protocol.get("protocol") != BUDGET_PROTOCOL:
        raise ValueError("不是预算试点的冻结评估协议")
    metadata = protocol["budget_pilot"]["candidates"]
    blocks = sorted({str(row["block"]) for row in metadata})
    by_block_arm: dict[tuple[str, str], dict[str, Any]] = {}
    for row in metadata:
        key = (str(row["block"]), str(row["arm"]))
        if key in by_block_arm:
            raise ValueError(f"块/臂重复：{key}")
        by_block_arm[key] = row
    expected = {
        (block, arm) for block in blocks for arm in ("baseline24", "wide24", "long96")
    }
    if set(by_block_arm) != expected:
        raise ValueError("块/臂与预登记不一致")

    relative_to_parent: dict[str, dict[str, dict[str, list[float]]]] = {}
    block_rows: dict[str, dict[str, Any]] = {block: {} for block in blocks}
    for block in blocks:
        for arm in ("baseline24", "wide24", "long96"):
            row = by_block_arm[(block, arm)]
            rows = _delta_rows(protocol, out_dir, str(row["id"]), str(row["parent_ref"]))
            lengths = {domain: len(rows[domain]) for domain in DOMAINS}
            if lengths["duel"] + lengths["mixed"] != lengths["pooled"]:
                raise ValueError("配对行域长度不相加")
            relative_to_parent.setdefault(block, {})[arm] = rows
            block_rows[block][arm] = {
                "candidate": str(row["id"]),
                "parent_ref": str(row["parent_ref"]),
                "vs_parent": {domain: _stats(rows[domain]) for domain in DOMAINS},
            }

    contrasts: dict[str, Any] = {}
    for name, (left_arm, right_arm) in BASE_CONTRASTS.items():
        pooled_by_block = []
        domain_pooled: dict[str, list[float]] = {domain: [] for domain in DOMAINS}
        per_block: dict[str, Any] = {}
        for block in blocks:
            values = _subtract(
                relative_to_parent[block][left_arm],
                relative_to_parent[block][right_arm],
            )
            block_stat = {domain: _stats(values[domain]) for domain in DOMAINS}
            per_block[block] = block_stat
            pooled_by_block.append(block_stat["pooled"]["mean"])
            for domain in DOMAINS:
                domain_pooled[domain].extend(values[domain])
        domain_stats = {domain: _stats(domain_pooled[domain]) for domain in DOMAINS}
        positive_blocks = sum(value > 0.0 for value in pooled_by_block)
        promising = bool(
            name != "wide24_minus_long96"
            and domain_stats["pooled"]["mean"] > 0.0
            and domain_stats["duel"]["mean"] > 0.0
            and domain_stats["mixed"]["mean"] > 0.0
            and domain_stats["pooled"]["ci95_low"] > 0.0
            and positive_blocks >= 3
        )
        contrasts[name] = {
            "left_arm": left_arm,
            "right_arm": right_arm,
            "direction": "left minus right",
            "domains": domain_stats,
            "positive_blocks": positive_blocks,
            "blocks": per_block,
            "classification": (
                "replicated_positive_signal" if promising else "not_confirmed"
            )
            if name != "wide24_minus_long96"
            else "descriptive_only",
        }

    return {
        "protocol": BUDGET_PROTOCOL,
        "analysis": "old through-common-default paired ruler; development only",
        "blocks": blocks,
        "per_block": block_rows,
        "contrasts": contrasts,
        "promotion_or_default_change": False,
        "note": (
            "Nominally 95% row-level intervals are preregistered development "
            "descriptors, not independent confirmation. Reused opponents were "
            "part of prior development evidence."
        ),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    result = analyze_budget_protocol(protocol, args.out_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".tmp")
    temp.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(args.out)
    print(
        json.dumps(
            {
                name: {
                    "mean": row["domains"]["pooled"]["mean"],
                    "ci95": [
                        row["domains"]["pooled"]["ci95_low"],
                        row["domains"]["pooled"]["ci95_high"],
                    ],
                    "positive_blocks": row["positive_blocks"],
                    "classification": row["classification"],
                }
                for name, row in result["contrasts"].items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
