#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "cloudcomb/board.hpp"
#include "cloudcomb/bot.hpp"
#include "cloudcomb/card.hpp"
#include "cloudcomb/game.hpp"

namespace cloudcomb {

// A manual record is deliberately independent of the hidden deck order and RNG.
// It only stores information the player can see or confirm. Rule-derived values
// (scores, legality, damage, eliminations, rank scores) are still computed here.
struct VisiblePlayerState {
    Board board;
    int hp = 0;
    bool never_lost = true;
    int out_round = 0; // 0 while alive
};

struct VisiblePendingAction {
    int player = -1;
    int position = 0;
    std::optional<Card> card; // only needed for another player's initial card
};

struct VisibleSelectionRecord {
    int player = -1;
    int card_index = 0; // zero-based index in the original selection card list
    int position = 0;
};

struct VisiblePairing {
    int a = -1;
    int b = -1;
    int mirror = 0; // 0 none, 1 = a is the mirror, 2 = b is the mirror
};

struct VisibleMatchPreview {
    int a = -1;
    int b = -1;
    int mirror = 0;
    int loser = -1;
    int damage = 0;
    int64_t score_a = 0;
    int64_t score_b = 0;
};

struct VisibleBattlePreview {
    std::vector<VisibleMatchPreview> matches;
    std::vector<int> hp_after;
    std::vector<int> damage_by_player;
    std::vector<std::string> errors;
    bool valid = true;
};

// A visible game is always a snapshot at the beginning of the current round,
// plus the records entered so far for that round. `SharedCard`/`SelectionCards`
// also carry the information that is public before actions are recorded.
struct VisibleGame {
    int version = 1;
    GameOptions options;
    SpecialEvent event = SpecialEvent::None;
    int round = 1;
    Phase phase = Phase::Initial;
    std::vector<VisiblePlayerState> players;
    double damage_rate = 1.0;
    int fought_rounds = 0;
    std::optional<Card> shared_card;
    std::vector<std::optional<Card>> initial_cards;
    std::vector<Card> selection_cards;
    std::vector<int> selection_order;
    std::vector<VisibleSelectionRecord> selection_records;
    std::vector<VisiblePendingAction> pending_actions;
    std::optional<Card> next_card;
    int pool1_remaining = 0;
    int pool2_remaining = 0;
    int pool2_cycle_total = 0;
    bool awaiting_battle = false;
    std::vector<std::string> assumptions;

    VisibleGame() = default;
    explicit VisibleGame(const GameOptions& options);
    static VisibleGame deserialize_state(const std::string& json);
    std::string serialize_state() const;

    int alive_count() const;
    bool is_alive(int player) const;
    std::optional<Card> card_for(int player) const;
    std::vector<int> selection_prefix_players() const;
    std::vector<int> selection_remaining_players() const;
    int selection_current_player() const;
    std::vector<Card> selection_remaining_cards() const;
    std::vector<int> selection_remaining_indices() const;
    std::vector<int> selection_available_indices() const;

    void set_shared_card(const Card& card);
    void set_initial_card(int player, const Card& card);
    void set_next_card(const std::optional<Card>& card);
    void set_selection_cards(const std::vector<Card>& cards);
    void set_selection_order(const std::vector<int>& order);
    void record_action(int player, int position, const std::optional<Card>& card,
                       std::optional<int> card_index);
    VisibleBattlePreview preview_battle(const std::vector<VisiblePairing>& pairings) const;
    void settle_battle_hp(const std::map<int, int>& new_hp);
    void settle_battle_pairings(const std::vector<VisiblePairing>& pairings);

    std::vector<MoveCandidate> analyze(int player) const;
    std::vector<std::string> analyze_missing(int player) const;
    bool analyze_ready(int player) const;

    // Creates the initial round-1 state. The options.event_option must already be
    // resolved to 1..9 (not "random").
  private:
    void apply_pending_actions();
    void settle_battle_after_damage();
    void advance_round();
    void apply_selection_records_to_players(const std::vector<VisibleSelectionRecord>& records);
};

} // namespace cloudcomb
