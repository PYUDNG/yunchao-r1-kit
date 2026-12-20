#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "cloudcomb/board.hpp"
#include "cloudcomb/card.hpp"

namespace cloudcomb {

struct GameOptions {
    int player_count = 2;
    int initial_hp = 150;
    int event_option = 0; // 0 = random, 1..9 = lgtbot event option
    SelectOrder select_order = SelectOrder::Sequential;
    ScoreMode score_mode = ScoreMode::Rank;
    std::string seed; // empty = random seed
};

struct PlayerState {
    Board board;
    int hp = 0;
    bool never_lost = true;
    int out_round = 0; // 0 while alive; elimination round once out
};

struct Action {
    int player = -1;
    int card = 0;     // only used for selection; 1-based card id
    int position = 0; // 0 = discard, 1..19 = place/replace
};

struct SelectionPick {
    int player = -1;
    int card_index = -1; // zero-based index in the originally drawn selection row
    int position = 0;
};

struct StepOutcome {
    bool ok = true;
    std::string error;
};

// Final rank scores from elimination rounds, matching MainStage::ComputeRankScores_.
// out_rounds[i] == 0 means player i is still alive.
std::vector<int64_t> rank_scores_from_out_rounds(const std::vector<int>& out_rounds);
// Shared event/pool and damage-rate rules. The manual visible-state core uses
// the same functions as the replayable Game state machine.
int base_card_count(SpecialEvent event);
int pool1_total(SpecialEvent event);
int pool2_total(SpecialEvent event);
double initial_damage_rate(int player_count);
double damage_rate_for(int player_count, int fought_rounds);

class Game {
  public:
    explicit Game(const GameOptions& options);

    // The state is a JSON string owned by the engine. The caller (workbench or
    // training loop) treats it as an opaque checkpoint and passes it back for
    // the next action, so RNG state is preserved exactly across CLI calls.
    static Game deserialize_state(const std::string& json);
    std::string serialize_state() const;

    StepOutcome apply(const std::vector<Action>& actions);

    const GameOptions& options() const { return options_; }
    int event_option() const { return options_.event_option; }
    SpecialEvent event() const { return event_; }
    const std::string& seed() const { return seed_; }

    int round() const { return round_; }
    int alive() const { return alive_; }
    Phase phase() const { return phase_; }
    bool is_over() const { return phase_ == Phase::GameOver; }

    const std::vector<PlayerState>& players() const { return players_; }
    bool is_alive(int player) const;
    int64_t total_score(int player) const;
    int64_t rank_score(int player) const;
    int64_t game_score(int player) const; // source PlayerScore semantics

    const std::optional<Card>& shared_card() const { return shared_card_; }
    const std::optional<Card>& initial_card(int player) const;
    const std::vector<Card>& selection_cards() const { return selection_cards_; }
    const std::vector<Card>& selection_drawn_cards() const { return selection_drawn_cards_; }
    const std::vector<SelectionPick>& selection_picks() const { return selection_picks_; }
    const std::vector<int>& selection_remaining() const { return selection_remaining_; }
    const std::vector<int>& selection_order_at_start() const { return selection_order_at_start_; }
    int current_player() const; // -1 unless selection round
    const std::optional<Card>& next_card() const { return next_card_; }
    const Card* card_for(int player) const;

    const std::vector<Card>& pool1() const { return pool1_; }
    std::size_t pool1_pos() const { return pool1_pos_; }
    int pool1_remaining() const;
    const std::vector<Card>& pool2() const { return pool2_; }
    std::size_t pool2_pos() const { return pool2_pos_; }
    int pool2_remaining() const;
    int pool1_initial_total() const;
    int pool2_initial_total() const;

    double damage_rate() const { return damage_rate_; }
    double initial_damage_rate() const { return initial_rate_; }
    int fought_rounds() const { return fought_round_; }

    uint64_t bot_counter() const { return bot_counter_; }
    void set_bot_counter(uint64_t value) { bot_counter_ = value; }

    const std::vector<std::string>& log() const { return log_; }
    void clear_log() { log_.clear(); }
    void append_log(std::string message) { log_.push_back(std::move(message)); }

    static bool is_selection_round(int round);

    // Serializes only the deterministic game state (for tests / debugging).
    const std::vector<std::map<int, int>>& fought_list() const { return fought_list_; }
    double initial_rate() const { return initial_rate_; }
    int last_mirror() const { return last_mirror_; }
    std::string rng_state_pool2() const;
    std::string rng_state_battle() const;
    std::string rng_state_selection_order() const;

  private:
    Game() = default;

    void initialize(const GameOptions& options);
    void start_new_round();
    void after_placement();
    void do_battle();
    void process_battle(int pid1, int pid2, bool mirror);
    void eliminate_after_battle();
    void finish_game();
    void prepare_initial_round();
    void prepare_selection_round();
    void prepare_normal_round();
    void apply_initial_or_normal(const std::vector<Action>& actions);
    void apply_selection(const Action& action);
    Card draw_from_pool2();
    Card draw_from_pool1();
    std::vector<Card> draw_balanced_cards(int count);
    static std::vector<Card> generate_base_cards(SpecialEvent event);
    int find_first_empty(const Board& board) const;
    GameOptions options_;
    SpecialEvent event_ = SpecialEvent::None;
    std::string seed_;
    int round_ = 0;
    int alive_ = 0;
    std::vector<PlayerState> players_;

    std::vector<Card> pool1_;
    std::size_t pool1_pos_ = 0;
    std::vector<Card> pool2_;
    std::size_t pool2_pos_ = 0;

    std::mt19937 pool2_rng_;
    std::mt19937 battle_rng_;
    std::mt19937 selection_order_rng_;

    std::vector<std::map<int, int>> fought_list_;
    double initial_rate_ = 1.0;
    double damage_rate_ = 1.0;
    int fought_round_ = 0;
    int last_mirror_ = -1;

    Phase phase_ = Phase::GameOver;
    std::optional<Card> next_card_;
    std::vector<std::optional<Card>> initial_cards_;
    std::optional<Card> shared_card_;
    std::vector<Card> selection_cards_;
    std::vector<Card> selection_drawn_cards_;
    std::vector<int> selection_card_indices_;
    std::vector<SelectionPick> selection_picks_;
    std::vector<int> selection_remaining_;
    std::vector<int> selection_order_at_start_;

    std::vector<std::string> log_;
    uint64_t bot_counter_ = 0;
};

} // namespace cloudcomb
