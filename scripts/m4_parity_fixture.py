#!/usr/bin/env python3
"""Generate the compact browser model-parity fixture for M4 tests.

The fixture stores only replay instructions and expected inference results;
neither model weights nor checkpoint buffers are written into the repository.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "tests" / "fixtures" / "model-parity.json"
sys.path.insert(0, str(ROOT))

from ml.analysis import ModelAnalyzer  # noqa: E402
from ml.engine import EngineClient  # noqa: E402
from ml.paths import default_model_path  # noqa: E402

SCENARIOS = [
    {
        "name": "initial_2p_none",
        "players": 2,
        "event": "none",
        "seed": "wasm-spike-initial",
        "initial_hp": 500,
        "select_order": "sequential",
        "score_mode": "rank",
        "steps": 0,
        "player": 0,
    },
    {
        "name": "normal_4p_valuable_one",
        "players": 4,
        "event": "valuable_one",
        "seed": "wasm-spike-normal",
        "initial_hp": 150,
        "select_order": "random",
        "score_mode": "rank",
        "steps": 2,
        "player": 0,
    },
    {
        "name": "normal_8p_april_fool",
        "players": 8,
        "event": "april_fool",
        "seed": "wasm-spike-april8",
        "initial_hp": 150,
        "select_order": "random",
        "score_mode": "rank",
        "steps": 2,
        "player": 0,
    },
    {
        "name": "selection_4p_foresee",
        "players": 4,
        "event": "foresee",
        "seed": "wasm-spike-selection",
        "initial_hp": 150,
        "select_order": "random",
        "score_mode": "rank",
        "steps": 7,
        "player": 0,
    },
]


def action_count(view: dict[str, Any]) -> int:
    if view["phase"] == "selection":
        return len(view.get("selection_cards", [])) * 20
    if view["phase"] in ("initial", "normal"):
        return 20
    return 0


def action_index(view: dict[str, Any], candidate: dict[str, Any]) -> int:
    position = int(candidate["position"])
    if view["phase"] == "selection":
        return (int(candidate.get("card_id", 0)) - 1) * 20 + position
    return position


def main() -> int:
    checkpoint = default_model_path()
    analyzer = ModelAnalyzer(checkpoint)
    fixture: dict[str, Any] = {
        "model": {
            "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
            "name": analyzer.metadata.get("name"),
            "iteration": analyzer.metadata.get("iteration"),
            "feature_version": analyzer.model.config.feature_version,
        },
        "scenarios": [],
    }
    with EngineClient() as engine:
        for scenario in SCENARIOS:
            options = {
                key: scenario[key]
                for key in (
                    "players",
                    "event",
                    "seed",
                    "initial_hp",
                    "select_order",
                    "score_mode",
                )
            }
            bots = ["greedy"] * scenario["players"]
            response = engine.call("new_game", **options)
            state = response["state"]
            view = response["view"]
            for _ in range(scenario["steps"]):
                response = engine.call("auto_step", state=state, bots=bots)
                state = response["state"]
                view = response["view"]
            player = scenario["player"]
            if not view["players"][player]["alive"]:
                raise AssertionError(f"{scenario['name']}: player {player} is not alive")
            analysis = engine.call("analyze", state=state, player=player, limit=180)
            candidates = analysis["candidates"]
            probabilities, raw_value = analyzer.score(view, player, candidates)
            value_map = analyzer.normalized_value_map(view)
            count = action_count(view)
            fixture["scenarios"].append(
                {
                    "name": scenario["name"],
                    "options": options,
                    "bots": bots,
                    "steps": scenario["steps"],
                    "player": player,
                    "phase": view["phase"],
                    "round": view["round"],
                    "action_count": count,
                    "candidate_actions": [
                        [int(item.get("card_id", 0)), int(item["position"])]
                        for item in candidates
                    ],
                    "probabilities": [float(value) for value in probabilities[:count]],
                    "raw_value": float(raw_value),
                    "value_map": [
                        {
                            "id": int(player_id),
                            "value": float(item["value"]),
                            "raw": float(item["raw"]),
                            "source": item["source"],
                        }
                        for player_id, item in sorted(value_map.items())
                    ],
                }
            )
            print(
                f"{scenario['name']}: phase={view['phase']} round={view['round']} "
                f"candidates={len(candidates)} actions={count}"
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
