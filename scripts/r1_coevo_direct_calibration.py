#!/usr/bin/env python3
"""Run, summarize, compare, and audit the direct same-table calibration."""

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

from ml.coevo_direct_calibration import (  # noqa: E402
    audit_outputs,
    compare_with_prior,
    expected_task_count,
    load_protocol,
    summarize_protocol,
    task_specs,
)


def _worker(
    protocol_path: str,
    spec: dict,
    out_dir: str,
    threads: int,
    overwrite: bool,
) -> dict:
    from ml.coevo_direct_calibration import load_protocol as worker_load, run_task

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


def _run(args: argparse.Namespace) -> int:
    protocol_path = args.protocol.resolve()
    out_dir = args.out_dir.resolve()
    protocol = load_protocol(protocol_path)
    specs = task_specs(protocol)
    by_id = {spec["id"]: spec for spec in specs}
    selected = specs
    if args.task_id:
        unknown = sorted(set(args.task_id) - set(by_id))
        if unknown:
            raise SystemExit(f"未知任务：{', '.join(unknown)}")
        selected = [by_id[task_id] for task_id in dict.fromkeys(args.task_id)]
    pending = selected
    if not args.overwrite:
        pending = []
        for spec in selected:
            path = out_dir / "tasks" / f"{spec['id']}.json"
            if path.is_file():
                print(f"cached task file {spec['id']}", flush=True)
            else:
                pending.append(spec)
    print(
        f"protocol={protocol['protocol']} selected={len(selected)} pending={len(pending)} "
        f"workers={args.workers} threads={args.threads}",
        flush=True,
    )
    started = time.perf_counter()
    failures: list[tuple[str, str]] = []
    completed = 0
    if pending:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(args.workers, len(pending)), mp_context=context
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
                for spec in pending
            }
            for future in concurrent.futures.as_completed(futures):
                task_id = futures[future]
                try:
                    result = future.result()
                    completed += 1
                    print(
                        f"saved {task_id}: games={result['games']} "
                        f"elapsed={result.get('elapsed_seconds', 0.0):.1f}s",
                        flush=True,
                    )
                except Exception as error:
                    failures.append((task_id, repr(error)))
                    print(f"FAILED {task_id}: {error!r}", flush=True)
    elapsed = time.perf_counter() - started
    print(
        f"finished pending={len(pending)} succeeded={completed} failed={len(failures)} "
        f"elapsed={elapsed:.1f}s",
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
    summary["wall_clock_seconds"] = elapsed
    _atomic_json(out_dir / "summary.json", summary)
    print(f"saved {out_dir / 'summary.json'}", flush=True)
    return 0


def _analyze(args: argparse.Namespace) -> int:
    protocol_path = args.protocol.resolve()
    out_dir = args.out_dir.resolve()
    protocol = load_protocol(protocol_path)
    summary_path = args.summary or (out_dir / "summary.json")
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else summarize_protocol(protocol, out_dir)
    )
    without_wall = {
        key: value for key, value in summary.items() if key != "wall_clock_seconds"
    }
    comparison = compare_with_prior(protocol, without_wall, args.prior_root.resolve())
    comparison["direct_summary_file"] = str(summary_path)
    _atomic_json(args.out, comparison)
    print(json.dumps({
        "classification": comparison["classification"],
        "passed_domains": comparison["passed_domains"],
        "domains": comparison["domains"],
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


def _audit(args: argparse.Namespace) -> int:
    protocol = load_protocol(args.protocol.resolve())
    out_dir = args.out_dir.resolve()
    summary = json.loads(args.summary.resolve().read_text(encoding="utf-8"))
    comparison = json.loads(args.comparison.resolve().read_text(encoding="utf-8"))
    summary_without_wall = {
        key: value for key, value in summary.items() if key != "wall_clock_seconds"
    }
    result = audit_outputs(protocol, out_dir, summary_without_wall, comparison)
    _atomic_json(args.out.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--task-id", action="append", default=None)
    p = sub.add_parser("analyze")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--prior-root", type=Path, required=True)
    p.add_argument("--summary", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("audit")
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--comparison", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if args.workers < 1 or args.threads < 1:
            parser.error("workers 与 threads 必须为正整数")
        return _run(args)
    if args.command == "analyze":
        return _analyze(args)
    return _audit(args)


if __name__ == "__main__":
    raise SystemExit(main())
