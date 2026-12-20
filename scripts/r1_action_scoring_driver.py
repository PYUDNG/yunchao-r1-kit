#!/usr/bin/env python3
"""Remote-only parallel driver for the preregistered action-scoring pilot."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--exp", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    repo = args.repo.resolve()
    exp = args.exp.resolve()
    sys.path.insert(0, str(repo))
    from ml.coevo_action_scoring import load_preregistration

    protocol = load_preregistration(repo / "experiments" / "r1-action-scoring-pilot-v1.json")
    manifest = {}
    for name, item in protocol["weights"].items():
        path = repo / item["local_path"]
        if not path.is_file():
            raise SystemExit(f"缺少冻结权重：{name} {path}")
        digest = _sha256(path)
        if digest != item["sha256"]:
            raise SystemExit(f"冻结权重哈希不符：{name} {digest}")
        manifest[name] = {"path": str(path), "sha256": digest}
    blocks = {row["id"]: row for row in protocol["blocks"]}
    runs = protocol["runs"]
    (exp / "logs").mkdir(parents=True, exist_ok=True)
    _write_json(exp / "frozen-weight-checks.json", manifest)
    started = time.time()
    status_rows = []

    def run_one(run: dict) -> dict:
        block = blocks[run["block"]]
        parent = repo / protocol["weights"][block["parent"]]["local_path"]
        opponents = [
            repo / protocol["weights"][name]["local_path"]
            for name in block["opponents"]
        ]
        output_dir = exp / run["output_rel"]
        log_path = exp / "logs" / f"{run['id']}.stdout.log"
        variant = protocol["variants"][run["arm"]]
        command = [
            sys.executable,
            str(repo / "scripts" / "r1_coevo_train.py"),
            "--name",
            run["name"],
            "--parent",
            str(parent),
            "--opponents",
            *[str(path) for path in opponents],
            "--output-dir",
            str(output_dir),
            "--lineage",
            str(block["slot"]),
            "--generation",
            "0",
            "--seed",
            str(block["seed"]),
            "--iterations",
            str(run["iterations"]),
            "--games-per-iteration",
            str(run["games_per_iteration"]),
            "--selfplay-fraction",
            str(protocol["training"]["selfplay_fraction"]),
            "--workers",
            "8",
            "--threads",
            "2",
            "--temperature",
            str(protocol["training"]["temperature"]),
            "--learning-rate",
            str(protocol["training"]["learning_rate"]),
            "--epochs",
            str(protocol["training"]["epochs"]),
            "--minibatch",
            str(protocol["training"]["minibatch"]),
            "--action-scoring",
            str(variant["action_scoring"]),
        ]
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["PYTHONPATH"] = str(repo)
        started_at = time.time()
        with log_path.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                command,
                cwd=str(repo),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        finished_at = time.time()
        return {
            "id": run["id"],
            "arm": run["arm"],
            "action_scoring": variant["action_scoring"],
            "returncode": int(completed.returncode),
            "started_unix": started_at,
            "finished_unix": finished_at,
            "elapsed_seconds": finished_at - started_at,
            "log": str(log_path),
            "command": command,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(run_one, run): run["id"] for run in runs}
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            status_rows.append(row)
            print(
                f"finished {row['id']} rc={row['returncode']} "
                f"elapsed={row['elapsed_seconds']:.1f}s",
                flush=True,
            )
            _write_json(
                exp / "driver-status.json",
                {
                    "protocol": protocol["protocol"],
                    "status": "running",
                    "started_unix": started,
                    "elapsed_seconds": time.time() - started,
                    "completed": sorted(status_rows, key=lambda x: x["id"]),
                },
            )
    failed = [row for row in status_rows if row["returncode"] != 0]
    _write_json(
        exp / "driver-status.json",
        {
            "protocol": protocol["protocol"],
            "status": "completed" if not failed else "failed",
            "started_unix": started,
            "finished_unix": time.time(),
            "elapsed_seconds": time.time() - started,
            "runs": sorted(status_rows, key=lambda x: x["id"]),
        },
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
