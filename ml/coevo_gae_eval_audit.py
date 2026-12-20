"""Independent local audit of GAE-pilot evaluation task records."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .coevo_gae_pilot import GAE_PROTOCOL
from .coevo_stress import (
    _model_entries,
    _row_plan,
    load_protocol,
    summarize_protocol,
    task_specs,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_gae_evaluation(
    protocol_path: Path,
    out_dir: Path,
    *,
    repo: Path,
    remote_repo_prefix: str | None = None,
) -> dict[str, Any]:
    protocol = load_protocol(protocol_path)
    if protocol.get("protocol") != GAE_PROTOCOL:
        raise ValueError("不是 GAE 试点评估协议")
    entries = _model_entries(protocol)
    for model_id, entry in entries.items():
        raw_path = str(entry["path"]).replace("\\", "/")
        if remote_repo_prefix and raw_path.startswith(remote_repo_prefix):
            path = repo / raw_path[len(remote_repo_prefix) :]
        elif remote_repo_prefix and "/evidence/" in raw_path:
            # Trained children live under the experiment evidence directory,
            # while frozen parents and opponents live under the repo.  The
            # cloud report records the POSIX absolute path of both.
            path = out_dir.parent.joinpath(
                *raw_path.split("/evidence/", 1)[1].split("/")
            )
        else:
            path = Path(entry["path"])
            if not path.is_absolute():
                path = repo / path
            elif not path.exists() and remote_repo_prefix:
                # Local audit on Windows may receive a POSIX remote path.
                remote = Path(str(entry["path"]).replace("\\", "/"))
                parts = remote.parts
                if "checkpoints" in parts:
                    path = repo.joinpath(*parts[parts.index("checkpoints") :])
        if not path.is_file():
            raise ValueError(f"评估权重不存在：{model_id} {path}")
        if _sha256(path) != entry["sha256"]:
            raise ValueError(f"评估权重哈希不符：{model_id}")

    specs = task_specs(protocol)
    task_files = {path.stem for path in (out_dir / "tasks").glob("*.json")}
    expected_ids = {spec["id"] for spec in specs}
    if task_files != expected_ids:
        missing = sorted(expected_ids - task_files)
        extra = sorted(task_files - expected_ids)
        raise ValueError(f"评估任务集合不符：missing={missing[:3]} extra={extra[:3]}")
    total_rows = 0
    task_audit: dict[str, Any] = {}
    for spec in specs:
        path = out_dir / "tasks" / f"{spec['id']}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("protocol") != protocol["protocol"] or payload.get("task") != spec:
            raise ValueError(f"任务身份不符：{spec['id']}")
        before = payload.get("model_sha256_before", {})
        if before != payload.get("model_sha256_after"):
            raise ValueError(f"推理前后哈希变化：{spec['id']}")
        needed = {spec["target_id"]}
        if spec["mode"] == "duel":
            needed.add(spec["opponent_id"])
        else:
            needed.update(entry["id"] for entry in protocol["opponents"])
        if set(before) != needed:
            raise ValueError(f"任务加载模型集合不符：{spec['id']}")
        for model_id, digest in before.items():
            if digest != entries[model_id]["sha256"]:
                raise ValueError(f"任务使用错误权重：{spec['id']} {model_id}")
        rows = payload["rows"]
        plan = _row_plan(protocol, spec)
        if len(rows) != len(plan) or int(payload.get("games", -1)) != len(plan):
            raise ValueError(f"局数或记录数错误：{spec['id']}")
        for index, (row, (seed, event, repeat, seats)) in enumerate(zip(rows, plan)):
            for field, expected in (
                ("seed", seed),
                ("event", event),
                ("players", len(seats)),
                ("target_id", spec["target_id"]),
                ("target_seat", seats.index(spec["target_id"])),
                ("seat_model_ids", seats),
                ("repeat_index", repeat),
            ):
                if row.get(field) != expected:
                    raise ValueError(
                        f"逐局计划不一致：{spec['id']} row={index} field={field}"
                    )
            scores = [int(value) for value in row["rank_scores"]]
            normalized = [float(value) for value in row["normalized_rank_scores"]]
            players = len(seats)
            expected_normalized = [value / (players - 1) for value in scores]
            if any(
                not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-9)
                for actual, expected in zip(normalized, expected_normalized)
            ):
                raise ValueError(f"归一化分数错误：{spec['id']} row={index}")
            if sum(scores) != 0 or not math.isclose(sum(normalized), 0.0, abs_tol=1e-9):
                raise ValueError(f"零和分数错误：{spec['id']} row={index}")
            target_seat = int(row["target_seat"])
            if float(row["target_normalized_score"]) != normalized[target_seat]:
                raise ValueError(f"目标归一化分错误：{spec['id']} row={index}")
            expected_first = scores[target_seat] == max(scores)
            if bool(row["target_is_first"]) != expected_first:
                raise ValueError(f"首位标记错误：{spec['id']} row={index}")
            if not isinstance(row.get("steps"), int) or row["steps"] < 1:
                raise ValueError(f"步数错误：{spec['id']} row={index}")
        total_rows += len(rows)
        task_audit[spec["id"]] = {
            "games": len(rows),
            "elapsed_seconds": payload.get("elapsed_seconds"),
        }
    if total_rows != 47520:
        raise ValueError(f"总评估局数应为47520，实际{total_rows}")
    recomputed = summarize_protocol(protocol, out_dir)
    saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    if (
        saved.get("protocol") != recomputed["protocol"]
        or saved.get("summary") != recomputed["summary"]
        or saved.get("comparisons") != recomputed["comparisons"]
    ):
        raise ValueError("云端 summary.json 与本地逐局重算不一致")
    return {
        "protocol": GAE_PROTOCOL,
        "passed": True,
        "task_count": len(specs),
        "total_games": total_rows,
        "summary_recomputed_matches_saved": True,
        "tasks": task_audit,
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--remote-repo-prefix", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit_gae_evaluation(
        args.protocol,
        args.out_dir,
        repo=args.repo,
        remote_repo_prefix=args.remote_repo_prefix,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: result[k] for k in ("passed", "task_count", "total_games")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
