"""Persistent client for the C++ rule engine.

The training loop talks to the same C++ rule engine and JSON command layer as
the workbench.  A persistent ``serve`` process avoids paying process startup
cost for every decision; the engine still owns all rule transitions and random
state.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = ROOT / "build" / ("cloudcomb_cli.exe" if os.name == "nt" else "cloudcomb_cli")


class EngineError(RuntimeError):
    """Raised when the engine reports a domain or protocol error."""


class EngineClient:
    """Thread-safe line-delimited JSON client for ``cloudcomb_cli serve``."""

    def __init__(self, binary: Path | str | None = None) -> None:
        self.binary = Path(binary) if binary is not None else DEFAULT_BINARY
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._process is None or self._process.poll() is not None:
            if not self.binary.is_file():
                raise EngineError(
                    f"规则引擎尚未构建：{self.binary}；请先运行 python scripts/build.py"
                )
            self._process = subprocess.Popen(
                [str(self.binary), "serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=ROOT,
                bufsize=1,
            )
        return self._process

    def call(self, command: str, **fields: Any) -> dict[str, Any]:
        """Executes one engine command and returns its JSON response."""
        request = {"command": command, **fields}
        line = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            process = self._ensure_started()
            assert process.stdin is not None
            assert process.stdout is not None
            process.stdin.write(line + "\n")
            process.stdin.flush()
            response_line = process.stdout.readline()
            if not response_line:
                stderr = ""
                if process.stderr is not None:
                    try:
                        stderr = process.stderr.read()
                    except OSError:
                        stderr = ""
                raise EngineError(
                    f"规则引擎进程意外退出（{process.poll()}）：{stderr.strip()[:500]}"
                )
        try:
            response = json.loads(response_line)
        except json.JSONDecodeError as error:
            raise EngineError(f"规则引擎返回了无法解析的内容：{response_line[:300]}") from error
        if not isinstance(response, dict):
            raise EngineError("规则引擎响应必须是 JSON 对象")
        if not response.get("ok"):
            raise EngineError(str(response.get("error", "规则引擎返回未知错误")))
        return response

    def close(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
            if process is None:
                return
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()

    def __enter__(self) -> EngineClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
