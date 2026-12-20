#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY="${YUNCHAO_PYTHON:-/root/miniconda3/bin/python}"
if [ ! -x "$PY" ]; then PY="$(command -v python3 || command -v python || true)"; fi
if [ -z "${PY:-}" ]; then echo "找不到 Python。请使用 PyTorch 2.1.2 基础镜像，或设置 YUNCHAO_PYTHON。"; exit 1; fi
echo "[bootstrap] python: $PY"
"$PY" - <<'PY'
import sys, json
try:
    import torch, numpy
except Exception as e:
    raise SystemExit("缺少 torch 或 numpy：" + str(e) + "\n请使用 PyTorch 2.1.2 基础镜像创建实例。")
print("[bootstrap] python", sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__)
PY
if ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
  echo "[bootstrap] 没有 C++ 编译器，尝试 apt-get install g++..."
  apt-get update -y && apt-get install -y g++
fi
echo "[bootstrap] verifying frozen model-only weights..."
"$PY" - <<'PY'
import hashlib, json
from pathlib import Path
root=Path.cwd()
spec=json.loads((root/'experiments/r1-generator-diagnostics-v1.json').read_text(encoding='utf-8'))
for ref,item in spec['weights'].items():
    p=root/item['local_path']
    if not p.exists(): raise SystemExit(f"missing weight {ref}: {p}")
    got=hashlib.sha256(p.read_bytes()).hexdigest()
    if got!=item['sha256']: raise SystemExit(f"sha256 mismatch {ref}: {got}")
print(f"[bootstrap] weights verified: {len(spec['weights'])}")
PY
echo "[bootstrap] building rule engine..."
"$PY" scripts/build.py
echo "[bootstrap] engine ready: $ROOT/build/cloudcomb_cli"
OUT="${YUNCHAO_DIAG_OUT:-/root/autodl-tmp/yunchao-diag-output/coevo-critic}"
if [ "${1:-}" = "--run" ]; then
  mkdir -p "$OUT"
  echo "[bootstrap] running read-only diagnostic -> $OUT"
  exec "$PY" scripts/r1_coevo_value_diagnostic.py --spec experiments/r1-generator-diagnostics-v1.json --workers "${YUNCHAO_WORKERS:-32}" --output-dir "$OUT"
fi
echo "[bootstrap] setup complete. 运行诊断： bash $ROOT/bootstrap.sh --run"
