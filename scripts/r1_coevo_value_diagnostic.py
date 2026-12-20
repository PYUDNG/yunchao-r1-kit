#!/usr/bin/env python3
"""Read-only value/critic diagnostic for the coevolution generator.

Samples the same kind of mix the frozen GAE pilot used (40% self-play and 60%
mixed-population tables at temperature 1.0), records old value predictions and
terminal returns, and computes calibration slices.  It never calls an
optimizer, saves weights, or changes a model.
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

from ml.generator_calibration import critic_calibration_report  # noqa: E402
from ml.games import ALL_EVENTS  # noqa: E402
from ml.model import load_model  # noqa: E402
from ml.provenance import code_commit, code_dirty  # noqa: E402
from ml.signal_diagnostics import SignalDiagnosticPool  # noqa: E402
from ml.signal_statistics import flatten_records  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameters_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _resolve_weight(spec: dict[str, Any], reference: str) -> tuple[Path, str]:
    weights = spec["weights"]
    if reference not in weights:
        raise SystemExit(f"权重表没有引用：{reference}")
    item = weights[reference]
    path = ROOT / item["local_path"]
    if not path.exists():
        raise SystemExit(f"权重不存在：{path}")
    actual = _sha256(path)
    if actual != item["sha256"]:
        raise SystemExit(f"权重 SHA-256 不匹配：{reference} {actual}")
    return path, actual


def run_target(
    spec: dict[str, Any], target: dict[str, Any], output_root: Path, *, workers: int
) -> dict[str, Any]:
    plan = spec["critic_calibration"]
    target_id = str(target["id"])
    target_dir = output_root / target_id
    if target_dir.exists() and any(target_dir.iterdir()):
        raise SystemExit(f"诊断输出目录非空，拒绝覆盖：{target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path, model_sha = _resolve_weight(spec, target["model_ref"])
    model, model_metadata = load_model(model_path)
    model = model.to("cpu").eval()
    initial_digest = _parameters_digest(model)
    opponent_manifests: list[dict[str, Any]] = []
    opponent_models = []
    for opponent_ref in target["opponent_refs"]:
        opponent_path, opponent_sha = _resolve_weight(spec, opponent_ref)
        opponent, opponent_metadata = load_model(opponent_path)
        opponent = opponent.to("cpu").eval()
        opponent_models.append(opponent)
        opponent_manifests.append(
            {
                "ref": opponent_ref,
                "path": str(opponent_path),
                "sha256": opponent_sha,
                "name": opponent_metadata.get("name"),
                "iteration": opponent_metadata.get("iteration"),
            }
        )
    started = time.perf_counter()
    seed = int(target["seed"])
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    with SignalDiagnosticPool(
        model, checkpoint_opponents=opponent_models, workers=workers
    ) as pool:
        for iteration in range(int(plan["iterations"])):
            batch_records = pool.collect_evolution(
                rng,
                iteration=iteration,
                games=int(plan["games_per_iteration"]),
                selfplay_fraction=float(plan["selfplay_fraction"]),
                player_choices=tuple(int(value) for value in plan["players"]),
                event_choices=tuple(str(value) for value in plan["events"]),
                temperature=float(plan["temperature"]),
            )
            records.extend(batch_records)
            if iteration == 0 or (iteration + 1) % 6 == 0:
                print(
                    f"{target_id}: iteration {iteration + 1}/{plan['iterations']} "
                    f"decisions={len(records)} elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    arrays = flatten_records(records, training_return_scale="legacy")
    np.savez_compressed(target_dir / "records.npz", **arrays)
    calibration = critic_calibration_report(
        arrays,
        gae_lambda=float(spec["gae_lambda_for_recompute"]),
        gamma=float(spec["gae_gamma_for_recompute"]),
    )
    final_digest = _parameters_digest(model)
    if initial_digest != final_digest:
        raise RuntimeError("诊断过程中模型参数发生变化")
    summary = {
        "protocol": spec["protocol"],
        "target_id": target_id,
        "role": target["role"],
        "block": target.get("block"),
        "arm": target.get("arm"),
        "parent_ref": target.get("parent_ref"),
        "seed": seed,
        "sampling": {
            "iterations": int(plan["iterations"]),
            "games_per_iteration": int(plan["games_per_iteration"]),
            "games": int(plan["iterations"]) * int(plan["games_per_iteration"]),
            "selfplay_fraction": float(plan["selfplay_fraction"]),
            "temperature": float(plan["temperature"]),
            "players": list(plan["players"]),
            "events": list(plan["events"]),
        },
        "model": {
            "ref": target["model_ref"],
            "path": str(model_path),
            "sha256": model_sha,
            "name": model_metadata.get("name"),
            "iteration": model_metadata.get("iteration"),
        },
        "opponents": opponent_manifests,
        "decisions": int(len(arrays["value"])),
        "games": int(len(np.unique(arrays["game_id"]))),
        "read_only_check": {
            "initial_parameter_digest_sha256": initial_digest,
            "final_parameter_digest_sha256": final_digest,
            "parameters_unchanged": initial_digest == final_digest,
            "checkpoint_written": False,
        },
        "diagnostic_code_commit": code_commit(),
        "diagnostic_code_dirty": code_dirty(),
        "elapsed_seconds": time.perf_counter() - started,
        "calibration_sha256": "",
    }
    _write_json(target_dir / "calibration.json", calibration)
    summary["calibration_sha256"] = _sha256(target_dir / "calibration.json")
    _write_json(target_dir / "summary.json", summary)
    print(
        f"done {target_id}: decisions={summary['decisions']} games={summary['games']} "
        f"elapsed={summary['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="R1 共同演化生成器只读价值诊断")
    parser.add_argument(
        "--spec",
        type=Path,
        default=ROOT / "experiments/r1-generator-diagnostics-v1.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "checkpoints/r1/diagnostics/generator-readonly-v1/coevo-critic",
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--target",
        action="append",
        default=None,
        help="只运行指定 target id（可重复）；默认运行预登记的全部 target",
    )
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    targets = spec["critic_calibration"]["targets"]
    if args.target is not None:
        wanted = set(args.target)
        known = {target["id"] for target in targets}
        if wanted - known:
            raise SystemExit(f"未知 target：{sorted(wanted - known)}")
        targets = [target for target in targets if target["id"] in wanted]
    if args.workers < 1:
        raise SystemExit("workers 必须为正数")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "index.json"
    index: dict[str, Any] = {
        "protocol": spec["protocol"],
        "status": "in_progress",
        "diagnostic_code_commit": code_commit(),
        "diagnostic_code_dirty": code_dirty(),
        "targets": {},
    }
    if index_path.exists():
        existing = json.loads(index_path.read_text(encoding="utf-8"))
        if existing.get("targets"):
            index["targets"] = existing["targets"]
    for target in targets:
        target_id = str(target["id"])
        if target_id in index["targets"]:
            print(f"skip existing {target_id}", flush=True)
            continue
        index["targets"][target_id] = run_target(
            spec, target, args.output_dir, workers=args.workers
        )
        index["status"] = "in_progress"
        _write_json(index_path, index)
    index["status"] = "complete" if len(index["targets"]) == len(
        spec["critic_calibration"]["targets"]
    ) else "partial"
    _write_json(index_path, index)
    print(f"saved {index_path}; status={index['status']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
