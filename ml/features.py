"""Fixed-size numerical features derived from the engine's public view.

Feature engineering reads public state only and never decides legality or
scores; those remain in the C++ engine.  The layout is versioned so a checkpoint
records exactly which encoder it was trained with.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FEATURE_VERSION = 6
SUPPORTED_FEATURE_VERSIONS = (4, 5, 6)

BOARD_POSITIONS = 19
ACTION_POSITIONS = 20  # 0 = discard, 1..19 = board positions
MAX_PLAYERS = 8
MAX_SELECTION_CARDS = 9  # alive + 1, at most 8 + 1
ACTION_DIM = MAX_SELECTION_CARDS * ACTION_POSITIONS
BASE_ACTION_FEATURES = 11
DIRECTION_ACTION_FEATURES = 9
GLOBAL_ACTION_FEATURES = 1
ACTION_FEATURE_DIM = (
    BASE_ACTION_FEATURES
    + 3 * DIRECTION_ACTION_FEATURES
    + GLOBAL_ACTION_FEATURES
)

PHASES = ("initial", "normal", "selection")
DIRECTION_VALUES = ((3, 4, 8), (1, 5, 9), (2, 6, 7))
DIRECTION_KEYS = ("backslash", "vertical", "slash")

BOARD_FEATURES = 19 * 11
PLAYER_STATS = 9
PLAYER_LINE_COUNTS = 15 * 4
PLAYER_FEATURES = BOARD_FEATURES + PLAYER_STATS + PLAYER_LINE_COUNTS
CARD_FEATURES = 10
GLOBAL_FEATURES = 7 + 3 + 8

FEATURE_DIM_V4 = (
    MAX_PLAYERS * PLAYER_FEATURES
    + CARD_FEATURES  # current card
    + MAX_SELECTION_CARDS * CARD_FEATURES
    + GLOBAL_FEATURES
)

# The resolved event is public at the start of a game.  The first nine entries
# are one-hot; the next four are effect flags so the combination event
# (AprilFool) is represented by the same effects as its components.  The last
# ten entries encode the publicly visible next card (only foresight events
# expose it).
EVENT_KEYS = (
    "none",
    "big_coming",
    "polarization",
    "big_gone",
    "windfall",
    "palette",
    "valuable_one",
    "foresee",
    "april_fool",
)
EVENT_EFFECT_KEYS = ("windfall", "palette", "valuable_one", "foresee")
EVENT_EFFECTS = {
    "none": (0, 0, 0, 0),
    "big_coming": (0, 0, 0, 0),
    "polarization": (0, 0, 0, 0),
    "big_gone": (0, 0, 0, 0),
    "windfall": (1, 0, 0, 0),
    "palette": (0, 1, 0, 0),
    "valuable_one": (0, 0, 1, 0),
    "foresee": (0, 0, 0, 1),
    "april_fool": (1, 1, 1, 1),
}
EVENT_FEATURES = len(EVENT_KEYS)
EVENT_EFFECT_FEATURES = len(EVENT_EFFECT_KEYS)
EVENT_TAIL_FEATURES = EVENT_FEATURES + EVENT_EFFECT_FEATURES + CARD_FEATURES
FEATURE_DIM_V5 = FEATURE_DIM_V4 + EVENT_TAIL_FEATURES

# Version 6 appends public information that v5 omitted: the exact remaining
# composition of both pools and each player's status in the current selection
# order. The C++ engine exposes these as two length-28 count arrays in the same
# card-type order used here.
NORMAL_CARD_TYPES = tuple(
    (backslash, vertical, slash)
    for backslash in DIRECTION_VALUES[0]
    for vertical in DIRECTION_VALUES[1]
    for slash in DIRECTION_VALUES[2]
)
POOL_CARD_TYPE_COUNT = len(NORMAL_CARD_TYPES) + 1  # 27 normal types plus wild
POOL_COUNT_FEATURES = 2 * POOL_CARD_TYPE_COUNT
SELECTION_FEATURES_PER_PLAYER = 4
SELECTION_FEATURE_COUNT = MAX_PLAYERS * SELECTION_FEATURES_PER_PLAYER
V6_TAIL_FEATURES = POOL_COUNT_FEATURES + SELECTION_FEATURE_COUNT
FEATURE_DIM_V6 = FEATURE_DIM_V5 + V6_TAIL_FEATURES
FEATURE_DIM = FEATURE_DIM_V6


def _card_features(card: Any) -> np.ndarray:
    features = np.zeros(CARD_FEATURES, dtype=np.float32)
    if card is None:
        return features
    values = tuple(int(value) for value in card)
    if values == (10, 10, 10):
        features[0] = 1.0
        return features
    for direction, value in enumerate(values):
        if value in DIRECTION_VALUES[direction]:
            features[1 + direction * 3 + DIRECTION_VALUES[direction].index(value)] = 1.0
    return features


def _board_features(board: list[Any]) -> np.ndarray:
    features = np.zeros(BOARD_FEATURES, dtype=np.float32)
    for index, cell in enumerate(board):
        offset = index * 11
        if cell is None:
            features[offset] = 1.0
            continue
        values = tuple(int(value) for value in cell)
        if values == (10, 10, 10):
            features[offset + 1] = 1.0
            continue
        for direction, value in enumerate(values):
            if value in DIRECTION_VALUES[direction]:
                features[offset + 2 + direction * 3 + DIRECTION_VALUES[direction].index(value)] = 1.0
    return features


def _player_features(player: dict[str, Any], initial_hp: int) -> np.ndarray:
    board = _board_features(player.get("board", []))
    hp_ratio = float(player.get("hp", 0)) / max(float(initial_hp), 1.0)
    completed_lines = player.get("completed_lines", [])
    line_count = int(player.get("line_count", len(completed_lines)))
    stats = np.array(
        [
            1.0 if player.get("alive") else 0.0,
            hp_ratio,
            float(player.get("total_score", 0)) / 1000.0,
            float(player.get("base_score", 0)) / 1000.0,
            float(line_count) / 15.0,
            float(player.get("filled_count", 0)) / 19.0,
            1.0 if player.get("never_lost") else 0.0,
            float(player.get("out_round", 0)) / 50.0,
            float(player.get("rank_score", 0)) / 1000.0,
        ],
        dtype=np.float32,
    )
    line_counts = np.zeros(PLAYER_LINE_COUNTS, dtype=np.float32)
    raw_counts = player.get("line_counts", [])
    if raw_counts:
        array = np.asarray(raw_counts, dtype=np.float32)
        if array.shape != (15, 4):
            raise ValueError(f"line_counts 形状错误：{array.shape} != (15, 4)")
        line_counts = (array / 5.0).reshape(-1)
    return np.concatenate((board, stats, line_counts))


def _ordered_players(view: dict[str, Any], player: int) -> list[dict[str, Any]]:
    players = sorted(view["players"], key=lambda item: int(item["id"]))
    self_player = next(item for item in players if int(item["id"]) == player)
    others = [item for item in players if int(item["id"]) != player]
    others.sort(
        key=lambda item: (
            0 if item.get("alive") else 1,
            -float(item.get("total_score", 0)),
            -float(item.get("hp", 0)),
            int(item.get("out_round", 0)),
            int(item["id"]),
        )
    )
    return [self_player] + others


def feature_dim(feature_version: int = FEATURE_VERSION) -> int:
    if feature_version == 4:
        return FEATURE_DIM_V4
    if feature_version == 5:
        return FEATURE_DIM_V5
    if feature_version == 6:
        return FEATURE_DIM_V6
    raise ValueError(f"不支持的特征版本 {feature_version!r}")


def _encode_view_v4(view: dict[str, Any], player: int) -> np.ndarray:
    """Encodes the public state using the M1 v4 feature layout."""
    phase = str(view["phase"])
    if phase not in PHASES:
        raise ValueError(f"无法编码阶段 {phase!r}")
    options = view.get("options", {})
    initial_hp = int(options.get("initial_hp", 150))
    players = int(options.get("players", len(view["players"])))

    pieces: list[np.ndarray] = []
    for ordered in _ordered_players(view, player):
        pieces.append(_player_features(ordered, initial_hp))
    for _ in range(MAX_PLAYERS - len(view["players"])):
        pieces.append(np.zeros(PLAYER_FEATURES, dtype=np.float32))

    if phase == "selection":
        current_card = None
    else:
        current_card = view.get("shared_card")
        if current_card is None and phase == "initial":
            initial_cards = view.get("initial_cards", [])
            if 0 <= player < len(initial_cards):
                current_card = initial_cards[player]
    pieces.append(_card_features(current_card))

    selection_cards = view.get("selection_cards", []) if phase == "selection" else []
    for index in range(MAX_SELECTION_CARDS):
        card = selection_cards[index] if index < len(selection_cards) else None
        pieces.append(_card_features(card))

    global_features = np.zeros(GLOBAL_FEATURES, dtype=np.float32)
    if 2 <= players <= 8:
        global_features[players - 2] = 1.0
    phase_offset = 7
    global_features[phase_offset + PHASES.index(phase)] = 1.0
    tail = phase_offset + 3
    global_features[tail + 0] = float(view.get("round", 0)) / 50.0
    global_features[tail + 1] = float(view.get("alive", 0)) / 8.0
    global_features[tail + 2] = float(view.get("pool1_remaining", 0)) / 60.0
    global_features[tail + 3] = float(view.get("pool2_remaining", 0)) / 60.0
    global_features[tail + 4] = float(view.get("damage_rate", 1.0)) / 2.0
    global_features[tail + 5] = float(view.get("fought_rounds", 0)) / 40.0
    global_features[tail + 6] = float(initial_hp) / 1000.0
    global_features[tail + 7] = float(len(selection_cards)) / MAX_SELECTION_CARDS
    pieces.append(global_features)

    features = np.concatenate(pieces)
    if features.shape != (FEATURE_DIM_V4,):
        raise AssertionError(f"特征维度错误：{features.shape} != ({FEATURE_DIM_V4},)")
    return features


def encode_view(
    view: dict[str, Any],
    player: int,
    feature_version: int = FEATURE_VERSION,
) -> np.ndarray:
    """Encodes the public state from one acting player's point of view.

    Versions 4 and 5 share the same leading block.  Version 5 appends the
    resolved event, its effect flags, and the publicly revealed next card.
    """
    if feature_version not in SUPPORTED_FEATURE_VERSIONS:
        raise ValueError(f"不支持的特征版本 {feature_version!r}")
    base = _encode_view_v4(view, player)
    if feature_version == 4:
        return base

    event = view.get("event")
    if isinstance(event, dict):
        event_key = str(event.get("key", "unknown"))
    else:
        event_key = str(event or "unknown")
    if event_key not in EVENT_KEYS:
        raise ValueError(f"无法编码事件 {event_key!r}")

    event_features = np.zeros(EVENT_TAIL_FEATURES, dtype=np.float32)
    event_features[EVENT_KEYS.index(event_key)] = 1.0
    effect_offset = EVENT_FEATURES
    event_features[
        effect_offset : effect_offset + EVENT_EFFECT_FEATURES
    ] = np.asarray(EVENT_EFFECTS[event_key], dtype=np.float32)
    card_offset = effect_offset + EVENT_EFFECT_FEATURES
    event_features[card_offset:] = _card_features(view.get("next_card"))

    v5_features = np.concatenate((base, event_features))
    if v5_features.shape != (FEATURE_DIM_V5,):
        raise AssertionError(
            f"v5 特征维度错误：{v5_features.shape} != ({FEATURE_DIM_V5},)"
        )
    if feature_version == 5:
        return v5_features

    pool_features = []
    for key in ("pool1_remaining_counts", "pool2_remaining_counts"):
        raw_counts = view.get(key)
        if raw_counts is None:
            raise ValueError(f"特征 v6 需要引擎提供 {key}")
        counts = np.asarray(raw_counts, dtype=np.float32)
        if counts.shape != (POOL_CARD_TYPE_COUNT,):
            raise ValueError(
                f"{key} 长度错误：{counts.shape} != ({POOL_CARD_TYPE_COUNT},)"
            )
        pool_features.append(counts / 5.0)

    selection_order = [int(value) for value in view.get("selection_order", [])]
    selection_remaining = {
        int(value) for value in view.get("selection_remaining", [])
    }
    selection_current = int(view.get("selection_current", -1))
    selection_rank = {
        player_id: index for index, player_id in enumerate(selection_order)
    }
    selection_features = np.zeros(SELECTION_FEATURE_COUNT, dtype=np.float32)
    for slot, ordered in enumerate(_ordered_players(view, player)):
        player_id = int(ordered["id"])
        if str(view["phase"]) != "selection" or player_id not in selection_rank:
            continue
        offset = slot * SELECTION_FEATURES_PER_PLAYER
        selection_features[offset] = (selection_rank[player_id] + 1) / float(
            MAX_PLAYERS
        )
        selection_features[offset + 1] = 1.0 if player_id == selection_current else 0.0
        selection_features[offset + 2] = (
            1.0 if player_id not in selection_remaining else 0.0
        )
        selection_features[offset + 3] = (
            1.0
            if player_id in selection_remaining and player_id != selection_current
            else 0.0
        )

    features = np.concatenate((v5_features, *pool_features, selection_features))
    if features.shape != (FEATURE_DIM,):
        raise AssertionError(f"特征维度错误：{features.shape} != ({FEATURE_DIM},)")
    return features


def action_count(view: dict[str, Any]) -> int:
    """Number of legal action indices in the current stage."""
    phase = str(view["phase"])
    if phase == "selection":
        return len(view.get("selection_cards", [])) * ACTION_POSITIONS
    if phase in ("initial", "normal"):
        return ACTION_POSITIONS
    return 0


def action_from_index(view: dict[str, Any], index: int) -> tuple[int, int]:
    """Returns ``(card_id, position)`` for an action index."""
    count = action_count(view)
    if index < 0 or index >= count:
        raise ValueError(f"行动索引越界：{index}（合法数量 {count}）")
    position = index % ACTION_POSITIONS
    card_id = index // ACTION_POSITIONS + 1 if view["phase"] == "selection" else 0
    return card_id, position


def action_index(view: dict[str, Any], card_id: int, position: int) -> int:
    """Maps a legal ``(card_id, position)`` to a compact action index."""
    if position < 0 or position >= ACTION_POSITIONS:
        raise ValueError(f"位置越界：{position}")
    if view["phase"] == "selection":
        if card_id < 1:
            raise ValueError(f"选秀卡牌编号无效：{card_id}")
        index = (card_id - 1) * ACTION_POSITIONS + position
    else:
        index = position
    if index >= action_count(view):
        raise ValueError(f"行动不在当前合法空间内：{index}")
    return index


def build_action_features(
    view: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> np.ndarray:
    """Builds action-indexed features from engine ``analyze`` candidates.

    Per direction we keep the line's digit-count composition before and after
    the move (plus wild counts), not separate compatibility/matched-value flags.
    Those derived quantities are recoverable from the count vectors.
    """
    features = np.zeros((ACTION_DIM, ACTION_FEATURE_DIM), dtype=np.float32)
    base = np.zeros(BASE_ACTION_FEATURES, dtype=np.float32)
    directions = np.zeros(3 * DIRECTION_ACTION_FEATURES, dtype=np.float32)
    seen: set[int] = set()
    for candidate in candidates:
        index = action_index(
            view,
            int(candidate.get("card_id", 0)),
            int(candidate["position"]),
        )
        if index in seen:
            raise ValueError(f"候选行动重复：{index}")
        seen.add(index)
        base[:] = (
            float(candidate.get("new_total", 0)) / 1000.0,
            float(candidate.get("delta", 0)) / 1000.0,
            float(candidate.get("new_base", 0)) / 1000.0,
            float(candidate.get("new_bonus", 0)) / 10.0,
            float(candidate.get("line_count", 0)) / 15.0,
            float(candidate.get("filled_count", 0)) / 19.0,
            1.0 if candidate.get("target_empty") else 0.0,
            1.0 if candidate.get("discard") else 0.0,
            1.0 if int(candidate.get("card_id", 0)) > 0 else 0.0,
            float(candidate.get("card_id", 0)) / 9.0,
            float(candidate.get("position", 0)) / 19.0,
        )
        direction_data = candidate.get("directions", {})
        for direction_index, key in enumerate(DIRECTION_KEYS):
            info = direction_data.get(key, {}) if isinstance(direction_data, dict) else {}
            offset = direction_index * DIRECTION_ACTION_FEATURES
            directions[offset + 0] = float(info.get("line_length", 0)) / 5.0
            before = info.get("value_counts_before", [0, 0, 0])
            after = info.get("value_counts_after", [0, 0, 0])
            for value_index in range(3):
                directions[offset + 1 + value_index] = (
                    float(before[value_index]) / 5.0 if value_index < len(before) else 0.0
                )
                directions[offset + 5 + value_index] = (
                    float(after[value_index]) / 5.0 if value_index < len(after) else 0.0
                )
            directions[offset + 4] = float(info.get("wild_before", 0)) / 5.0
            directions[offset + 8] = float(info.get("wild_after", 0)) / 5.0
        row = np.concatenate(
            (
                base,
                directions,
                np.array(
                    [
                        float(candidate.get("value_potential_delta", 0)) / 1000.0,
                    ],
                    dtype=np.float32,
                ),
            )
        )
        features[index] = row
    expected = action_count(view)
    if len(seen) != expected:
        raise ValueError(f"候选行动数量不完整：{len(seen)} != {expected}")
    return features


def actors_for(view: dict[str, Any]) -> list[int]:
    """Returns the actors whose decisions are expected in the current stage."""
    phase = view["phase"]
    if phase == "selection":
        current = int(view.get("selection_current", -1))
        return [current] if current >= 0 else []
    if phase in ("initial", "normal"):
        return [int(player["id"]) for player in view["players"] if player.get("alive")]
    return []
