"""Project-relative model path defaults shared by tools and tests."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Prefer the current R1 production model. Keep the previous M2 and M1
# checkpoints as fallbacks for environments that have not downloaded it yet.
MODEL_CANDIDATES = (
    ROOT / "checkpoints" / "r1" / "latest.pt",
    ROOT / "checkpoints" / "m2" / "latest.pt",
    ROOT / "checkpoints" / "m1" / "latest.pt",
)


def default_model_path() -> Path:
    for path in MODEL_CANDIDATES:
        if path.is_file():
            return path
    return MODEL_CANDIDATES[0]
