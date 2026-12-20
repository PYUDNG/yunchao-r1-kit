"""Model-backed workbench analysis over all engine-enumerated legal actions.

The rule engine still owns legality and scoring.  This module only encodes
public views, runs the policy/value network, and applies the zero-sum
normalization of final rank scores described in ADR-023.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .features import (
    action_count,
    action_index,
    build_action_features,
    encode_view,
)
from .model import PolicyValueNet, load_model, masked_log_softmax


class ModelAnalyzer:
    """Loads one checkpoint and scores legal actions for a public view."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.model, self.metadata = load_model(self.path)
        self.model.eval()

    @torch.no_grad()
    def score(
        self,
        view: dict[str, Any],
        player: int,
        candidates: list[dict[str, Any]],
    ) -> tuple[np.ndarray, float]:
        if not any(int(item["id"]) == player for item in view["players"]):
            raise ValueError("玩家编号无效")
        observation = encode_view(
            view,
            player,
            feature_version=self.model.config.feature_version,
        )
        action_features = build_action_features(view, candidates)
        tensor = torch.from_numpy(observation).unsqueeze(0)
        action_tensor = torch.from_numpy(action_features).unsqueeze(0)
        logits, values = self.model(tensor, action_tensor)
        counts = torch.tensor([action_count(view)], dtype=torch.long)
        probabilities = masked_log_softmax(logits, counts).exp()[0].cpu().numpy()
        return probabilities, float(values[0].cpu().item()) * 100.0

    @torch.no_grad()
    def raw_values(
        self,
        view: dict[str, Any],
        players: list[int],
    ) -> dict[int, float]:
        """Returns raw value-head outputs in final-rank-score units."""
        if not players:
            return {}
        feature_version = self.model.config.feature_version
        observations = np.stack(
            [encode_view(view, int(player), feature_version=feature_version) for player in players]
        )
        values = self.model.state_value(torch.from_numpy(observations))
        return {
            int(player): float(value.cpu().item()) * 100.0
            for player, value in zip(players, values)
        }

    @torch.no_grad()
    def normalized_value_map(
        self,
        view: dict[str, Any],
    ) -> dict[int, dict[str, float | int | str | bool]]:
        """Returns value details for every player with zero-sum calibration."""
        players = list(view.get("players", []))
        alive = [int(item["id"]) for item in players if item.get("alive")]
        result: dict[int, dict[str, float | int | str | bool]] = {}
        for item in players:
            if not item.get("alive"):
                exact = float(item.get("rank_score", 0.0))
                result[int(item["id"])] = {
                    "value": exact,
                    "raw": exact,
                    "shift": 0.0,
                    "alive": 0,
                    "normalized": False,
                    "source": "exact",
                }
        if not alive:
            return result
        if bool(view.get("game_over")):
            for item in players:
                exact = float(item.get("rank_score", 0.0))
                result[int(item["id"])] = {
                    "value": exact,
                    "raw": exact,
                    "shift": 0.0,
                    "alive": int(bool(item.get("alive"))),
                    "normalized": False,
                    "source": "exact",
                }
            return result

        raw_values = self.raw_values(view, alive)
        dead_total = sum(
            float(item.get("rank_score", 0.0))
            for item in players
            if not item.get("alive")
        )
        shift = -(dead_total + sum(raw_values.values())) / max(len(alive), 1)
        for player in alive:
            result[player] = {
                "value": raw_values[player] + shift,
                "raw": raw_values[player],
                "shift": shift,
                "alive": 1,
                "normalized": True,
                "source": "model",
            }
        return result

    def rank_value_details(
        self,
        view: dict[str, Any],
        player: int,
    ) -> dict[str, float | int | str]:
        """Returns zero-sum-normalized, raw, and adjustment values.

        Final rank scores sum to zero.  Eliminated players already have their
        final rank score; the remaining prediction residual is spread evenly
        over the alive players.  This is a structural calibration, not a rule
        change, and does not alter the checkpoint.
        """
        try:
            target = int(player)
        except (TypeError, ValueError) as error:
            raise ValueError("玩家编号无效") from error
        players = list(view.get("players", []))
        record = next((item for item in players if int(item["id"]) == target), None)
        if record is None:
            raise ValueError("玩家编号无效")
        return self.normalized_value_map(view)[target]

    @torch.no_grad()
    def normalized_value(self, view: dict[str, Any], player: int) -> float:
        """Convenience wrapper used by search leaf evaluation."""
        return float(self.rank_value_details(view, player)["value"])


def analyze_candidates(
    analyzer: ModelAnalyzer,
    view: dict[str, Any],
    player: int,
    candidates: list[dict[str, Any]],
    *,
    limit: int,
) -> dict[str, Any]:
    """Adds model probabilities and sorts engine candidates by model preference."""
    if not candidates:
        raise ValueError("没有可分析的候选行动")
    probabilities, _ = analyzer.score(view, player, candidates)
    value_details = analyzer.rank_value_details(view, player)
    expected_rank_score = float(value_details["value"])
    scored: list[dict[str, Any]] = []
    for candidate in candidates:
        index = action_index(
            view,
            int(candidate.get("card_id", 0)),
            int(candidate["position"]),
        )
        item = dict(candidate)
        item["model_probability"] = float(probabilities[index])
        scored.append(item)
    scored.sort(key=lambda item: (-item["model_probability"], int(item["position"])))
    returned = scored[: max(1, limit)]
    for rank, item in enumerate(returned):
        item["recommended"] = rank == 0
    metadata = analyzer.metadata or {}
    model_name = metadata.get("name", "模型")
    if view["phase"] == "selection":
        card = None
        cards = list(view.get("selection_cards", []))
    else:
        card = view.get("shared_card")
        if card is None and view["phase"] == "initial":
            initial_cards = view.get("initial_cards", [])
            if 0 <= player < len(initial_cards):
                card = initial_cards[player]
        cards = []
    return {
        "ok": True,
        "phase": view["phase"],
        "phase_name": view.get("phase_name", view["phase"]),
        "round": view.get("round", 0),
        "player": player,
        "limit": limit,
        "analyzer": "model",
        "model_name": model_name,
        "model_value": expected_rank_score,
        "model_value_raw": float(value_details["raw"]),
        "model_value_shift": float(value_details["shift"]),
        "value_normalization": "zero_sum" if value_details["normalized"] else "exact",
        "feature_version": analyzer.model.config.feature_version,
        "note": (
            f"{model_name} 分析：按模型策略概率排序；预计终局名次分 "
            f"{expected_rank_score:+.0f}（零和校准后的学习模型值，非规则裁判）。"
        ),
        "card": card,
        "cards": cards,
        "candidates": returned,
    }
