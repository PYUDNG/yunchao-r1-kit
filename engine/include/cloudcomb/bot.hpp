#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "cloudcomb/game.hpp"

namespace cloudcomb {

struct DirectionCandidateInfo {
    int line_index = -1;
    int line_length = 0;
    int filled_before = 0;
    int filled_after = 0;
    std::array<int, 3> value_counts_before{0, 0, 0};
    std::array<int, 3> value_counts_after{0, 0, 0};
    int wild_before = 0;
    int wild_after = 0;
    int card_value = 0;
    int matched_before = 0;
    int matched_after = 0;
    bool compatible_before = false;
    bool compatible_after = false;
    bool complete_before = false;
    bool complete_after = false;
    bool newly_complete = false;
    bool breaks = false;
    bool all_wild_partial = false;
    int remaining = 0;
    int full_line_score = 0;
};

struct MoveCandidate {
    int card_id = 0; // 0 for initial/normal; 1-based for selection
    int position = 0; // 0 = discard
    bool discard = false;
    int64_t new_total = 0;
    int64_t delta = 0;
    int new_base = 0;
    int new_bonus = 0;
    int line_count = 0;
    int potential = 0;
    int potential_before = 0;
    int potential_delta = 0;
    int value_potential_before = 0;
    int value_potential_after = 0;
    int value_potential_delta = 0;
    int filled_count = 0;
    bool target_empty = false;
    std::array<DirectionCandidateInfo, 3> directions{};
};

// Enumerates and ranks every legal action for one player. This is the shared
// engine reasoning primitive used by M0's greedy baseline and by the workbench
// analysis endpoint. It is a one-step heuristic; the learned model arrives in M1.
std::vector<MoveCandidate> enumerate_moves(const Game& game, int player);

// The same one-step candidate evaluation over an already recorded board. The
// manual visible-state core calls this shared primitive; it does not duplicate
// the rule and feature calculations in the browser.
MoveCandidate evaluate_board_candidate(const Board& board, SpecialEvent event, int card_id,
                                       const Card& card, int position);

bool is_valid_bot_name(const std::string& name);
std::string normalize_bot_name(const std::string& name);

// Chooses actions for every actor in the current stage using the given bot per
// player. Missing entries default to "random".
std::vector<Action> choose_bot_actions(const Game& game,
                                       const std::vector<std::string>& bots,
                                       uint64_t nonce);

// One automatic stage step (normal/initial round = all actors; selection = current actor).
StepOutcome auto_step(Game& game, const std::vector<std::string>& bots);

// Runs until game over or max_steps. The number of executed steps is reported.
StepOutcome auto_to_end(Game& game, const std::vector<std::string>& bots, int max_steps,
                        int* steps);

} // namespace cloudcomb
