#!/usr/bin/env python3
"""Read-only frozen-exam fingerprints for ADR-080 P1a snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model import load_model, masked_log_softmax  # noqa: E402
from ml.policy_diversity import pair_indices, policy_row_diagnostics  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exam", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1008)
    args = parser.parse_args()
    if len(args.model) < 2:
        raise SystemExit("至少需要两只模型")
    torch.set_num_threads(args.threads)
    names: list[str] = []
    paths: list[str] = []
    for item in args.model:
        if "=" not in item:
            raise SystemExit(f"模型参数应为 name=path：{item}")
        name, path = item.split("=", 1)
        names.append(name)
        paths.append(path)
    exam = np.load(args.exam, allow_pickle=False)
    rows = len(exam["action_counts"])
    count = len(names)
    pairs = pair_indices(count)
    pair_tensor = torch.tensor(pairs, dtype=torch.long)
    tv_sum = np.zeros(len(pairs), dtype=np.float64)
    different_sum = np.zeros(len(pairs), dtype=np.float64)
    entropy_sum = np.zeros(count, dtype=np.float64)
    hashes: list[str] = []
    metadata: list[dict] = []
    models = []
    for name, path in zip(names, paths):
        p = Path(path)
        hashes.append(hashlib.sha256(p.read_bytes()).hexdigest())
        model, meta = load_model(p)
        if model.config.feature_version != 5 or model.config.input_dim != 2365:
            raise SystemExit(f"快照不是特征v5/2365：{name} {model.config}")
        models.append(model.to("cpu").eval())
        metadata.append({"name": name, "path": path, "metadata_name": meta.get("name")})
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, rows, args.batch_size):
            end = min(start + args.batch_size, rows)
            obs = torch.from_numpy(exam["observations"][start:end])
            acts = torch.from_numpy(exam["action_features"][start:end])
            counts = torch.from_numpy(exam["action_counts"][start:end].astype(np.int64))
            logits = torch.stack([model(obs, acts)[0] for model in models], dim=0)
            log_probs = masked_log_softmax(logits, counts)
            diagnostics = policy_row_diagnostics(log_probs, pair_tensor)
            tv_sum += diagnostics["tv"].sum(axis=0)
            different_sum += diagnostics["different"].sum(axis=0)
            entropy_sum += diagnostics["entropy"].sum(axis=0)
    elapsed = time.perf_counter() - started
    mean_tv = tv_sum / rows
    mean_different = different_sum / rows
    matrix_tv = np.zeros((count, count), dtype=np.float64)
    matrix_different = np.zeros((count, count), dtype=np.float64)
    for index, (left, right) in enumerate(pairs):
        matrix_tv[left, right] = matrix_tv[right, left] = mean_tv[index]
        matrix_different[left, right] = matrix_different[right, left] = mean_different[index]
    result = {
        "diagnostic": "r1-coevolution-p1a-frozen-exam-behavior",
        "exam": str(args.exam),
        "rows": rows,
        "threads": args.threads,
        "elapsed_seconds": elapsed,
        "models": metadata,
        "model_sha256": hashes,
        "names": names,
        "mean_policy_entropy_nats": (entropy_sum / rows).tolist(),
        "matrix_tv": matrix_tv.tolist(),
        "matrix_top1_different": matrix_different.tolist(),
        "note": "One-step behavior on the default-driven P0 development exam; not strength or sealed-confirmation evidence.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"saved {args.output}; models={count} rows={rows} elapsed={elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
