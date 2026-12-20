"""Lightweight per-decision metadata for read-only learning-signal diagnostics.

The normal collectors keep only tensors.  When a diagnostic destination is
provided they additionally retain scalar state information and the value
prediction already computed for PPO.  These helpers do not change sampling,
scoring, or training updates.
"""

from __future__ import annotations

from typing import Any


def new_player_record(*, diagnostic: bool) -> dict[str, list[Any]]:
    """Creates the per-player buffers used by rollout and league collectors."""
    record: dict[str, list[Any]] = {
        "observations": [],
        "action_features": [],
        "actions": [],
        "action_counts": [],
        "log_probs": [],
        "values": [],
    }
    if diagnostic:
        record["_diagnostic"] = True
        record["phases"] = []
        record["rounds"] = []
        record["alive_counts"] = []
    return record


def append_decision_context(record: dict[str, Any], view: dict[str, Any]) -> None:
    """Records public state descriptors at the moment a model acts."""
    if not record.get("_diagnostic"):
        return
    record["phases"].append(str(view["phase"]))
    record["rounds"].append(int(view.get("round", 0) or 0))
    record["alive_counts"].append(int(view.get("alive", 0) or 0))


def append_game_diagnostics(
    destination: list[dict[str, Any]] | None,
    per_player: dict[int, dict[str, Any]],
    *,
    game_index: int,
    seed: str,
    players: int,
    event: str,
    rewards: dict[int, float],
    steps: int,
) -> None:
    """Emits compact records after a game ends and terminal returns are known."""
    if destination is None:
        return
    for player, record in per_player.items():
        count = len(record["observations"])
        if count == 0:
            continue
        reward = float(rewards[player])
        for index in range(count):
            destination.append(
                {
                    "local_game_index": int(game_index),
                    "seed": str(seed),
                    "players": int(players),
                    "event": str(event),
                    "seat": int(player),
                    "phase": str(record["phases"][index]),
                    "round": int(record["rounds"][index]),
                    "alive": int(record["alive_counts"][index]),
                    "decision_index": int(index),
                    "seat_decisions": int(count),
                    "value": float(record["values"][index]),
                    "return": reward,
                    "steps": int(steps),
                }
            )
