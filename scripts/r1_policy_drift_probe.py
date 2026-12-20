#!/usr/bin/env python3
"""Exploratory read-only policy-drift probe on the existing P0 frozen exam.

The exam states were collected from the default model's R1-L games.  Distances
here therefore describe one-step policy movement on that fixed state panel;
they are not training-distribution distances, a quality score, or confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model import load_model, masked_log_softmax  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if len(x) < 2 or x.std() <= 1e-15 or y.std() <= 1e-15:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _load_probabilities(
    model: torch.nn.Module,
    observations: torch.Tensor,
    action_features: torch.Tensor,
    counts: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(observations), batch_size):
            stop = min(start + batch_size, len(observations))
            logits, _ = model(observations[start:stop], action_features[start:stop])
            log_probs = masked_log_softmax(logits, counts[start:stop])
            outputs.append(log_probs.exp())
    return torch.cat(outputs, dim=0)


def _movement(parent_p: torch.Tensor, child_p: torch.Tensor) -> dict[str, float]:
    tv = (parent_p - child_p).abs().sum(dim=-1)
    child_diff = parent_p.argmax(dim=-1) != child_p.argmax(dim=-1)
    eps = 1.0e-12
    kl = (
        parent_p * (parent_p.clamp_min(eps).log() - child_p.clamp_min(eps).log())
    ).sum(dim=-1)
    return {
        "mean_tv": float(tv.mean().item()),
        "top1_disagreement_rate": float(child_diff.float().mean().item()),
        "mean_kl_parent_to_child": float(kl.mean().item()),
    }


def _with_quality_correlations(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    tv_quality = _pearson(
        [row["mean_tv"] for row in rows], [row["quality_contrast_pooled"] for row in rows]
    )
    top1_quality = _pearson(
        [row["top1_disagreement_rate"] for row in rows],
        [row["quality_contrast_pooled"] for row in rows],
    )
    kl_quality = _pearson(
        [row["mean_kl_parent_to_child"] for row in rows],
        [row["quality_contrast_pooled"] for row in rows],
    )
    per_run: dict[str, Any] = {}
    for run in sorted({row["run"] for row in rows}):
        subset = [row for row in rows if row["run"] == run]
        if len(subset) >= 3:
            per_run[run] = {
                "tv_quality_pearson": _pearson(
                    [row["mean_tv"] for row in subset],
                    [row["quality_contrast_pooled"] for row in subset],
                ),
                "top1_quality_pearson": _pearson(
                    [row["top1_disagreement_rate"] for row in subset],
                    [row["quality_contrast_pooled"] for row in subset],
                ),
            }
    return {
        "all_rows_tv_quality_pearson": tv_quality,
        "all_rows_top1_quality_pearson": top1_quality,
        "all_rows_kl_quality_pearson": kl_quality,
        "per_run": per_run,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="R1 生成器策略漂移只读探针")
    parser.add_argument(
        "--exam",
        type=Path,
        default=ROOT / "checkpoints/r1/diagnostics/coevolution-p0/benchmark/exam/exam-k16.npz",
    )
    parser.add_argument(
        "--trace-protocol",
        type=Path,
        default=ROOT / "experiments/r1-coevolution-generation-trace-v1.json",
    )
    parser.add_argument(
        "--trace-analysis",
        type=Path,
        default=ROOT
        / "checkpoints/r1/experiments/coevolution-generation-trace-v1/trace-analysis.json",
    )
    parser.add_argument(
        "--gae-protocol",
        type=Path,
        default=ROOT / "experiments/r1-coevolution-gae-pilot-v1.json",
    )
    parser.add_argument(
        "--gae-result",
        type=Path,
        default=ROOT
        / "checkpoints/r1/experiments/coevolution-gae-pilot-v1/result-summary.json",
    )
    parser.add_argument(
        "--trace-run-root",
        type=Path,
        default=ROOT / "checkpoints/r1/experiments/coevolution-generation-trace-v1/runs",
    )
    parser.add_argument(
        "--gae-run-root",
        type=Path,
        default=ROOT / "checkpoints/r1/experiments/coevolution-gae-pilot-v1/runs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "checkpoints/r1/diagnostics/generator-readonly-v1/policy-drift-probe.json",
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=504)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"输出已存在，拒绝覆盖：{args.output}")
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    with np.load(args.exam, allow_pickle=False) as loaded:
        observations = torch.from_numpy(loaded["observations"]).contiguous()
        action_features = torch.from_numpy(loaded["action_features"]).contiguous()
        counts = torch.from_numpy(loaded["action_counts"].astype(np.int64)).contiguous()
    rows = int(len(counts))
    trace_protocol = json.loads(args.trace_protocol.read_text(encoding="utf-8"))
    trace_analysis = json.loads(args.trace_analysis.read_text(encoding="utf-8"))
    gae_protocol = json.loads(args.gae_protocol.read_text(encoding="utf-8"))
    gae_result = json.loads(args.gae_result.read_text(encoding="utf-8"))

    cache: dict[str, torch.Tensor] = {}
    model_manifest: dict[str, dict[str, Any]] = {}

    def probabilities(path: Path) -> torch.Tensor:
        key = str(path.resolve())
        if key not in cache:
            model, metadata = load_model(path)
            model = model.to("cpu").eval()
            cache[key] = _load_probabilities(
                model, observations, action_features, counts, args.batch_size
            )
            model_manifest[key] = {
                "path": key,
                "sha256": _sha256(path),
                "name": metadata.get("name"),
                "iteration": metadata.get("iteration"),
            }
        return cache[key]

    parent_paths: dict[str, Path] = {}
    for name, item in trace_protocol["frozen_weights"].items():
        parent_paths[name] = ROOT / item["local_path"]
        expected = item.get("sha256")
        if expected is not None and _sha256(parent_paths[name]) != expected:
            raise SystemExit(f"冻结父代 SHA-256 不匹配：{name}")
    trace_rows: list[dict[str, Any]] = []
    for run in trace_protocol["runs"]:
        run_id = str(run["id"])
        parent_name = str(run["parent"])
        parent_p = probabilities(parent_paths[parent_name])
        for timepoint in trace_analysis["timepoints"]:
            timepoint = int(timepoint)
            if timepoint == 48:
                path = args.trace_run_root / run_id / "latest.pt"
            else:
                path = (
                    args.trace_run_root
                    / run_id
                    / "snapshots"
                    / f"iteration-{timepoint:06d}.pt"
                )
            movement = _movement(parent_p, probabilities(path))
            trace_rows.append(
                {
                    "run": run_id,
                    "parent": parent_name,
                    "timepoint": timepoint,
                    "quality_contrast_pooled": float(
                        trace_analysis["runs"][run_id]["contrasts"]["pooled"][
                            "snapshot_curve"
                        ][str(timepoint)]
                    ),
                    **movement,
                }
            )
    gae_rows: list[dict[str, Any]] = []
    weights = gae_protocol["weights"]
    for block in gae_protocol["blocks"]:
        block_id = str(block["id"])
        parent_name = str(block["parent"])
        parent_p = probabilities(parent_paths[parent_name])
        for arm in ("mc", "gae"):
            child_id = f"gae-{block_id}-{arm}"
            path = args.gae_run_root / child_id / "latest.pt"
            manifest_key = str(path.resolve())
            movement = _movement(parent_p, probabilities(path))
            expected_sha = _sha256(path)
            if manifest_key in model_manifest:
                model_manifest[manifest_key]["sha256"] = expected_sha
            versus = gae_result["per_block"][block_id][arm]["vs_parent"]
            gae_rows.append(
                {
                    "block": block_id,
                    "parent": parent_name,
                    "arm": arm,
                    "candidate": child_id,
                    "quality_vs_parent_pooled": float(versus["pooled"]["mean"]),
                    "quality_vs_parent_duel": float(versus["duel"]["mean"]),
                    "quality_vs_parent_mixed": float(versus["mixed"]["mean"]),
                    **movement,
                }
            )
    payload = {
        "diagnostic": "r1-generator-policy-drift-probe-v1",
        "scope": (
            "exploratory read-only one-step policy movement on the existing "
            "default-driven P0 k16 exam; not training, not a quality score, not "
            "independent confirmation"
        ),
        "exam": {
            "path": str(args.exam.resolve()),
            "sha256": _sha256(args.exam),
            "rows": rows,
            "source": "R1-L default-model-driven states compressed in P0; 63 cells x 16 rows",
        },
        "code_commit": code_commit(),
        "code_dirty": code_dirty(),
        "trace_rows": trace_rows,
        "trace_correlations": _with_quality_correlations(trace_rows, "trace"),
        "gae_child_rows": gae_rows,
        "gae_trace_quality_correlations": {
            "mc_tv_vs_pooled_quality_pearson": _pearson(
                [row["mean_tv"] for row in gae_rows if row["arm"] == "mc"],
                [
                    row["quality_vs_parent_pooled"]
                    for row in gae_rows
                    if row["arm"] == "mc"
                ],
            ),
            "gae_tv_vs_pooled_quality_pearson": _pearson(
                [row["mean_tv"] for row in gae_rows if row["arm"] == "gae"],
                [
                    row["quality_vs_parent_pooled"]
                    for row in gae_rows
                    if row["arm"] == "gae"
                ],
            ),
        },
        "model_manifest": list(model_manifest.values()),
        "elapsed_seconds": time.perf_counter() - started,
        "notes": [
            "The exam is small and default-driven; it is not the parents' own training state distribution.",
            "Pearson correlations over 24 trace rows or 8 child rows are descriptive and unconfirmed.",
            "Quality contrasts are copied from the frozen development analyses; this probe adds no confirmation data.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"saved {args.output}; trace_rows={len(trace_rows)} gae_children={len(gae_rows)} "
        f"elapsed={payload['elapsed_seconds']:.1f}s"
    )
    print(
        "trace tv-quality pearson: "
        f"{payload['trace_correlations']['all_rows_tv_quality_pearson']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
