#!/usr/bin/env python3
"""Runs the pre-registered read-only heterogeneous stress test."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.coevo_stress import (  # noqa: E402
    expected_task_count,
    load_protocol,
    summarize_protocol,
    task_specs,
)


def _worker(
    protocol_path: str, spec: dict, out_dir: str, threads: int, overwrite: bool
) -> dict:
    from ml.coevo_stress import load_protocol as worker_load, run_task

    protocol = worker_load(protocol_path)
    return run_task(
        protocol,
        spec,
        Path(out_dir),
        threads=threads,
        overwrite=overwrite,
    )


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "experiments" / "r1-coevolution-stress-v1.json",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument(
        "--task-id",
        action="append",
        default=None,
        help="可选：只运行指定任务（用于正确性烟雾检查，不生成正式汇总）",
    )
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1:
        parser.error("workers 与 threads 必须为正整数")

    protocol_path = args.protocol.resolve()
    out_dir = args.out_dir.resolve()
    protocol = load_protocol(protocol_path)
    specs = task_specs(protocol)
    by_id = {spec["id"]: spec for spec in specs}
    selected = specs
    if args.task_id:
        unknown = sorted(set(args.task_id) - set(by_id))
        if unknown:
            parser.error(f"未知任务：{', '.join(unknown)}")
        selected = [by_id[task_id] for task_id in dict.fromkeys(args.task_id)]

    if args.summarize_only:
        summary = summarize_protocol(protocol, out_dir)
        _atomic_json(out_dir / "summary.json", summary)
        print(f"saved {out_dir / 'summary.json'}", flush=True)
        return 0

    tasks_to_run = selected
    if not args.overwrite:
        tasks_to_run = []
        for spec in selected:
            path = out_dir / "tasks" / f"{spec['id']}.json"
            if path.is_file():
                print(f"cached task file {spec['id']}", flush=True)
            else:
                tasks_to_run.append(spec)
    print(
        f"protocol={protocol['protocol']} selected={len(selected)} "
        f"pending={len(tasks_to_run)} workers={args.workers} threads={args.threads}",
        flush=True,
    )
    started = time.perf_counter()
    failures: list[tuple[str, str]] = []
    completed_payloads: list[dict] = []
    if tasks_to_run:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks_to_run)),
            mp_context=context,
        ) as executor:
            futures = {
                executor.submit(
                    _worker,
                    str(protocol_path),
                    spec,
                    str(out_dir),
                    args.threads,
                    args.overwrite,
                ): spec["id"]
                for spec in tasks_to_run
            }
            for future in concurrent.futures.as_completed(futures):
                task_id = futures[future]
                try:
                    result = future.result()
                    completed_payloads.append(result)
                    print(
                        f"saved {task_id}: games={result['games']} "
                        f"elapsed={result.get('elapsed_seconds', 0.0):.1f}s",
                        flush=True,
                    )
                except Exception as error:  # keep other shards' evidence on failure
                    failures.append((task_id, repr(error)))
                    print(f"FAILED {task_id}: {error!r}", flush=True)
    elapsed = time.perf_counter() - started
    print(
        f"finished pending={len(tasks_to_run)} succeeded={len(completed_payloads)} "
        f"failed={len(failures)} elapsed={elapsed:.1f}s",
        flush=True,
    )
    if failures:
        for task_id, error in failures:
            print(f"  {task_id}: {error}", flush=True)
        return 1
    if args.task_id or len(selected) != expected_task_count(protocol):
        print("subset run complete; no formal summary written", flush=True)
        return 0
    summary = summarize_protocol(protocol, out_dir)
    _atomic_json(out_dir / "summary.json", summary)
    for target_id, comparison in summary["comparisons"].items():
        duel = comparison["duel"]["overall"]
        mixed = comparison["mixed"]["overall"]
        print(
            f"{target_id}: {comparison['classification']} "
            f"duel={duel['mean_paired_gain']:.3f} "
            f"[{duel['ci95_low']:.3f},{duel['ci95_high']:.3f}] "
            f"mixed={mixed['mean_paired_gain']:.3f} "
            f"[{mixed['ci95_low']:.3f},{mixed['ci95_high']:.3f}]",
            flush=True,
        )
    print(f"saved {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
