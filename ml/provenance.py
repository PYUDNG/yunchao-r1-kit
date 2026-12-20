"""Code provenance helpers stored in checkpoints and generated artifacts."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _git_value(*arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip()


def code_commit() -> str:
    """Returns an explicit archive commit when running outside a Git checkout."""
    configured = os.environ.get("YUNCHAO_CODE_COMMIT")
    if configured:
        return configured.strip()
    archive_file = ROOT / ".git_commit"
    if archive_file.is_file():
        value = archive_file.read_text(encoding="utf-8").strip()
        if value:
            return value
    return _git_value("rev-parse", "HEAD")


def code_dirty() -> bool:
    configured = os.environ.get("YUNCHAO_CODE_DIRTY")
    if configured is not None:
        return configured.strip().lower() in {"1", "true", "yes"}
    archive_file = ROOT / ".git_dirty"
    if archive_file.is_file():
        value = archive_file.read_text(encoding="utf-8").strip().lower()
        return value in {"1", "true", "yes"}
    return bool(_git_value("status", "--porcelain"))
