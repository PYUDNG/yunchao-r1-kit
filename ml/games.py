"""Shared game setup helpers for training and evaluation.

The C++ engine remains the rule judge.  This module only selects the public
game configuration (player count, resolved event) and parses command-line
event lists.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .features import EVENT_KEYS

ALL_EVENTS = tuple(EVENT_KEYS)


def parse_event_choices(text: str) -> tuple[str, ...]:
    """Parses ``all``, ``none``, ``random`` or a comma-separated event list."""
    cleaned = text.strip()
    if cleaned in {"all", "*"}:
        return ALL_EVENTS
    if cleaned == "random":
        return ("random",)
    values = tuple(part.strip() for part in cleaned.split(",") if part.strip())
    if not values:
        raise ValueError("events 不能为空")
    allowed = {"random", *EVENT_KEYS}
    unknown = [value for value in values if value not in allowed]
    if unknown:
        raise ValueError(f"未知事件：{', '.join(unknown)}")
    return tuple(dict.fromkeys(values))


def choose_event(rng: np.random.Generator, event_choices: tuple[str, ...]) -> str:
    if not event_choices:
        raise ValueError("至少需要一个事件选择")
    return str(event_choices[int(rng.integers(0, len(event_choices)))])


def event_label(view: dict[str, Any]) -> str:
    event = view.get("event")
    if isinstance(event, dict):
        return str(event.get("key", "unknown"))
    return str(event or "unknown")
