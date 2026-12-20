#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "cloudcomb/board.hpp"
#include "cloudcomb/bot.hpp"
#include "cloudcomb/game.hpp"
#include "cloudcomb/rng.hpp"
#include "cloudcomb/visible.hpp"

using namespace cloudcomb;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool condition, const std::string& message, const char* file, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::cerr << "FAIL " << file << ":" << line << ": " << message << "\n";
    }
}

#define CHECK(condition) check((condition), #condition, __FILE__, __LINE__)
#define CHECK_EQ(actual, expected) \
    check((actual) == (expected), std::string(#actual) + " == " + #expected, __FILE__, __LINE__)

std::vector<int> first_alive_players(const Game& game) {
    std::vector<int> players;
    for (int player = 0; player < game.options().player_count; ++player) {
        if (game.is_alive(player)) {
            players.push_back(player);
        }
    }
    return players;
}

int first_empty_or_discard(const Board& board) {
    for (int position = 1; position <= 19; ++position) {
        if (board.card_at(position) == nullptr) {
            return position;
        }
    }
    return 0;
}

std::vector<Action> timeout_actions(const Game& game) {
    std::vector<Action> actions;
    if (game.phase() == Phase::Selection) {
        const int player = game.current_player();
        actions.push_back(Action{player, 1,
                                 first_empty_or_discard(game.players()[static_cast<std::size_t>(player)].board)});
        return actions;
    }
    for (int player = 0; player < game.options().player_count; ++player) {
        if (!game.is_alive(player)) {
            continue;
        }
        actions.push_back(Action{
            player, 0, first_empty_or_discard(game.players()[static_cast<std::size_t>(player)].board)});
    }
    return actions;
}

void test_timeout_baselines() {
    for (const bool sequential : {true, false}) {
        GameOptions options;
        options.player_count = 2;
        options.initial_hp = 500;
        options.event_option = 1; // none
        options.select_order = sequential ? SelectOrder::Sequential : SelectOrder::Random;
        options.score_mode = ScoreMode::Score;
        options.seed = "test";
        Game game(options);
        int steps = 0;
        while (!game.is_over() && steps < 5000) {
            const auto outcome = game.apply(timeout_actions(game));
            CHECK(outcome.ok);
            ++steps;
        }
        CHECK(game.is_over());
        const int expected0 = sequential ? 15 : 6;
        const int expected1 = sequential ? 6 : 15;
        std::cout << (sequential ? "sequential" : "random") << " baseline: p0="
                  << game.game_score(0) << " p1=" << game.game_score(1)
                  << " steps=" << steps << "\n";
        CHECK_EQ(game.game_score(0), expected0);
        CHECK_EQ(game.game_score(1), expected1);
    }
}

void test_all_lines_and_scoring() {
    const auto& lines = all_lines();
    CHECK_EQ(lines.size(), static_cast<std::size_t>(15));
    int direction_counts[3] = {0, 0, 0};
    for (const auto& line : lines) {
        ++direction_counts[static_cast<int>(line.direction)];
        CHECK(line.positions.size() >= 3);
    }
    CHECK_EQ(direction_counts[0], 5);
    CHECK_EQ(direction_counts[1], 5);
    CHECK_EQ(direction_counts[2], 5);

    Board board;
    board.fill(1, Card(3, 5, 2));
    board.fill(2, Card(4, 5, 6));
    board.fill(3, Card(8, 5, 7));
    CHECK_EQ(board.base_score(), 15);
    CHECK_EQ(board.line_count(), 1);
    const auto completed = board.completed_lines();
    CHECK_EQ(completed.size(), static_cast<std::size_t>(1));
    CHECK_EQ(completed[0], 5);
    const auto breakdown = board.breakdown(false);
    CHECK(breakdown.line_count == 1);
    CHECK(breakdown.lines[5].complete);
    CHECK_EQ(breakdown.lines[5].matched_value, 5);
    CHECK_EQ(breakdown.lines[5].score, 15);

    // Overwriting one cell breaks the column.
    board.fill(3, Card(8, 1, 7));
    CHECK_EQ(board.base_score(), 0);
    CHECK_EQ(board.line_count(), 0);

    // Wild card is independent in each direction; three wilds complete a length-3 line.
    Board wild;
    wild.fill(8, Card());
    wild.fill(13, Card());
    wild.fill(17, Card());
    CHECK_EQ(wild.base_score(), 30);
    CHECK_EQ(wild.line_count(), 1);
    CHECK_EQ(wild.valuable_one_bonus(), 0);
    CHECK_EQ(wild.total_score(true), 30);

    // A mixed line uses the wild as the same number in that line only.
    Board mixed;
    mixed.fill(8, Card(3, 1, 2));
    mixed.fill(13, Card());
    mixed.fill(17, Card());
    CHECK_EQ(mixed.base_score(), 9);
    CHECK_EQ(mixed.line_count(), 1);
    CHECK_EQ(mixed.breakdown(false).lines[0].matched_value, 3);

    // "有1吗": a complete line unified on 1 gets +12 per line.
    Board one;
    one.fill(1, Card(3, 1, 2));
    one.fill(2, Card(4, 1, 6));
    one.fill(3, Card(8, 1, 7));
    CHECK_EQ(one.base_score(), 3);
    CHECK_EQ(one.valuable_one_bonus(), 12);
    CHECK_EQ(one.total_score(false), 3);
    CHECK_EQ(one.total_score(true), 15);
    const auto one_breakdown = one.breakdown(true);
    CHECK(one_breakdown.lines[5].complete_one);
    CHECK_EQ(one_breakdown.valuable_one_bonus, 12);
    CHECK_EQ(one_breakdown.total_score, 15);

    // A full all-wild line does not get the valuable-one bonus.
    CHECK(!wild.breakdown(true).lines[0].complete_one);
}

void test_event_pools_and_flags() {
    struct Expected {
        int option;
        int pool1;
        int pool2;
    };
    const std::vector<Expected> expected = {
        {1, 56, 54}, // none
        {2, 38, 36}, // no 1
        {3, 38, 36}, // no 5
        {4, 38, 36}, // no 9
        {5, 56, 54}, // windfall
        {6, 59, 57}, // palette
        {7, 56, 54}, // valuable one
        {8, 56, 54}, // foresee
        {9, 59, 57}, // april fool
    };
    for (const auto& item : expected) {
        GameOptions options;
        options.player_count = 2;
        options.initial_hp = 500;
        options.event_option = item.option;
        options.seed = "pool-test";
        Game game(options);
        CHECK_EQ(game.pool1_initial_total(), item.pool1);
        CHECK_EQ(game.pool2_initial_total(), item.pool2);
        const int expected_remaining =
            (item.option == 5 || item.option == 9) ? item.pool2 : item.pool2 - 2;
        CHECK_EQ(game.pool2_remaining(), expected_remaining);
        CHECK_EQ(static_cast<int>(game.event()), item.option - 1);
    }

    CHECK(has_windfall(SpecialEvent::Windfall));
    CHECK(has_windfall(SpecialEvent::AprilFool));
    CHECK(has_colorful(SpecialEvent::Palette));
    CHECK(has_colorful(SpecialEvent::AprilFool));
    CHECK(has_valuable_one(SpecialEvent::ValuableOne));
    CHECK(has_valuable_one(SpecialEvent::AprilFool));
    CHECK(has_foresee(SpecialEvent::Foresee));
    CHECK(has_foresee(SpecialEvent::AprilFool));
    CHECK(!has_windfall(SpecialEvent::None));
}

void test_initial_deal() {
    {
        GameOptions options;
        options.player_count = 4;
        options.initial_hp = 500;
        options.event_option = 1;
        options.select_order = SelectOrder::Sequential;
        options.seed = "initial-deal";
        Game game(options);
        CHECK(game.phase() == Phase::Initial);
        CHECK_EQ(game.round(), 1);
        CHECK_EQ(game.pool2_remaining(), 50); // 54 - 4; balanced draw reinserts unused cards
        std::vector<Card> cards;
        for (int player = 0; player < 4; ++player) {
            CHECK(game.initial_card(player).has_value());
            CHECK(!game.initial_card(player)->is_wild());
            cards.push_back(*game.initial_card(player));
        }
        auto key_less = [](const Card& lhs, const Card& rhs) {
            if (lhs.sum() != rhs.sum()) return lhs.sum() < rhs.sum();
            if (lhs.point(1) != rhs.point(1)) return lhs.point(1) < rhs.point(1);
            if (lhs.point(0) != rhs.point(0)) return lhs.point(0) < rhs.point(0);
            return lhs.point(2) < rhs.point(2);
        };
        CHECK(std::is_sorted(cards.begin(), cards.end(), key_less));
    }
    {
        GameOptions options;
        options.player_count = 3;
        options.initial_hp = 500;
        options.event_option = 5; // windfall
        options.seed = "windfall";
        Game game(options);
        CHECK_EQ(game.pool2_remaining(), 54);
        for (int player = 0; player < 3; ++player) {
            CHECK(game.initial_card(player).has_value());
            CHECK(game.initial_card(player)->is_wild());
        }
    }
    {
        GameOptions options;
        options.player_count = 3;
        options.initial_hp = 500;
        options.event_option = 9; // april fool: windfall + palette
        options.seed = "april";
        Game game(options);
        CHECK_EQ(game.pool2_remaining(), 57);
        for (int player = 0; player < 3; ++player) {
            CHECK(game.initial_card(player).has_value());
            CHECK(game.initial_card(player)->is_wild());
        }
    }
}

void test_selection_schedule() {
    CHECK(!Game::is_selection_round(1));
    CHECK(!Game::is_selection_round(7));
    CHECK(Game::is_selection_round(8));
    CHECK(!Game::is_selection_round(14));
    CHECK(Game::is_selection_round(15));
    CHECK(!Game::is_selection_round(21));
    CHECK(Game::is_selection_round(22));
    CHECK(Game::is_selection_round(29));

    GameOptions options;
    options.player_count = 2;
    options.initial_hp = 500;
    options.event_option = 1;
    options.select_order = SelectOrder::Sequential;
    options.seed = "selection";
    Game game(options);
    for (int round = 1; round <= 7; ++round) {
        std::vector<Action> actions;
        for (const int player : first_alive_players(game)) {
            actions.push_back(Action{player, 0, 0});
        }
        const StepOutcome outcome = game.apply(actions);
        CHECK(outcome.ok);
    }
    CHECK(game.phase() == Phase::Selection);
    CHECK_EQ(game.round(), 8);
    CHECK_EQ(game.current_player(), 0);
    CHECK_EQ(game.selection_cards().size(), static_cast<std::size_t>(3));
    CHECK_EQ(game.selection_order_at_start().size(), static_cast<std::size_t>(2));
    CHECK_EQ(game.selection_order_at_start()[0], 0);
    CHECK_EQ(game.selection_order_at_start()[1], 1);
    CHECK_EQ(game.selection_remaining().size(), static_cast<std::size_t>(2));
    const std::vector<Card> drawn = game.selection_drawn_cards();
    CHECK_EQ(drawn.size(), static_cast<std::size_t>(3));
    CHECK(drawn == game.selection_cards());
    CHECK_EQ(game.selection_picks().size(), static_cast<std::size_t>(0));

    CHECK(game.apply({Action{0, 3, 0}}).ok);
    CHECK_EQ(game.current_player(), 1);
    CHECK_EQ(game.selection_cards().size(), static_cast<std::size_t>(2));
    CHECK_EQ(game.selection_picks().size(), static_cast<std::size_t>(1));
    CHECK_EQ(game.selection_picks()[0].player, 0);
    CHECK_EQ(game.selection_picks()[0].card_index, 2);
    CHECK_EQ(game.selection_picks()[0].position, 0);
    CHECK(game.selection_drawn_cards() == drawn);
    const std::string midway = game.serialize_state();
    Game resumed = Game::deserialize_state(midway);
    CHECK(resumed.serialize_state() == midway);
    CHECK(resumed.selection_drawn_cards() == drawn);
    CHECK_EQ(resumed.selection_picks().size(), static_cast<std::size_t>(1));
    CHECK_EQ(resumed.selection_picks()[0].card_index, 2);
    CHECK(resumed.apply({Action{1, 2, 0}}).ok);
    CHECK_EQ(resumed.phase(), Phase::Normal);
    CHECK_EQ(resumed.round(), 9);
    CHECK(game.apply({Action{1, 2, 0}}).ok);
    CHECK(game.phase() == Phase::Normal);
    CHECK_EQ(game.round(), 9);

    // Selection candidates include every card x every position.
    GameOptions four_options;
    four_options.player_count = 4;
    four_options.initial_hp = 500;
    four_options.event_option = 1;
    four_options.seed = "selection-four";
    Game four(four_options);
    for (int round = 1; round <= 7; ++round) {
        std::vector<Action> actions;
        for (const int player : first_alive_players(four)) {
            actions.push_back(Action{player, 0, 0});
        }
        CHECK(four.apply(actions).ok);
    }
    CHECK(four.phase() == Phase::Selection);
    CHECK_EQ(four.selection_cards().size(), static_cast<std::size_t>(5));
    const auto candidates = enumerate_moves(four, four.current_player());
    CHECK_EQ(candidates.size(), static_cast<std::size_t>(100));
    CHECK_EQ(candidates.front().card_id, 1);
    CHECK_EQ(four.selection_drawn_cards().size(), static_cast<std::size_t>(5));
    const int first_picker = four.current_player();
    CHECK(four.apply({Action{first_picker, 3, 0}}).ok);
    const int second_picker = four.current_player();
    CHECK(four.apply({Action{second_picker, 2, 0}}).ok);
    CHECK_EQ(four.phase(), Phase::Selection);
    CHECK_EQ(four.selection_picks().size(), static_cast<std::size_t>(2));
    CHECK_EQ(four.selection_picks()[0].player, first_picker);
    CHECK_EQ(four.selection_picks()[0].card_index, 2);
    CHECK_EQ(four.selection_picks()[1].player, second_picker);
    CHECK_EQ(four.selection_picks()[1].card_index, 1);
}

void test_rank_and_damage() {
    const auto scores = rank_scores_from_out_rounds({0, 0, 0});
    CHECK(scores == std::vector<int64_t>({0, 0, 0}));
    const auto tied_last = rank_scores_from_out_rounds({5, 5, 0});
    CHECK(tied_last == std::vector<int64_t>({-100, -100, 200}));
    const auto ordered = rank_scores_from_out_rounds({3, 4, 0});
    CHECK(ordered == std::vector<int64_t>({-200, 0, 200}));
    const auto all_tied = rank_scores_from_out_rounds({5, 5, 5});
    CHECK(all_tied == std::vector<int64_t>({0, 0, 0}));
    const auto two = rank_scores_from_out_rounds({3, 0});
    CHECK(two == std::vector<int64_t>({-100, 100}));

    for (const int players : {2, 3, 4, 5, 6, 7, 8}) {
        GameOptions options;
        options.player_count = players;
        options.initial_hp = 500;
        options.event_option = 1;
        options.seed = "damage-rate";
        Game game(options);
        const double expected = std::pow(2.7182818284590452354, players / 6.0) /
                                2.7182818284590452354;
        CHECK(std::abs(game.initial_damage_rate() - expected) < 1e-12);
        CHECK(std::abs(game.damage_rate() - expected) < 1e-12);
    }

    // High-HP two-player timeout game reaches pool exhaustion with both alive.
    {
        GameOptions options;
        options.player_count = 2;
        options.initial_hp = 1000;
        options.event_option = 1;
        options.seed = "test";
        Game game(options);
        int steps = 0;
        const StepOutcome outcome = auto_to_end(game, {"timeout", "timeout"}, 5000, &steps);
        CHECK(outcome.ok);
        CHECK(game.is_over());
        CHECK_EQ(game.alive(), 2);
        CHECK_EQ(game.rank_score(0), 0);
        CHECK_EQ(game.rank_score(1), 0);
    }

    // Low-HP two-player game ends with one survivor.
    {
        GameOptions options;
        options.player_count = 2;
        options.initial_hp = 50;
        options.event_option = 1;
        options.seed = "test";
        Game game(options);
        int steps = 0;
        const StepOutcome outcome = auto_to_end(game, {"greedy", "greedy"}, 5000, &steps);
        CHECK(outcome.ok);
        CHECK(game.is_over());
        CHECK_EQ(game.alive(), 1);
        const int alive_player = first_alive_players(game)[0];
        CHECK_EQ(game.rank_score(alive_player), 100);
        CHECK_EQ(game.rank_score(1 - alive_player), -100);
    }
}

void test_full_games() {
    int games = 0;
    for (int players = 2; players <= 8; ++players) {
        for (const int event_option : {1, 2, 3, 4, 5, 6, 7, 8, 9}) {
            GameOptions options;
            options.player_count = players;
            options.initial_hp = (players == 2 ? 50 : 80);
            options.event_option = event_option;
            options.select_order = SelectOrder::Sequential;
            options.seed = "full-" + std::to_string(players) + "-" + std::to_string(event_option);
            Game game(options);
            int steps = 0;
            const auto outcome = auto_to_end(game, {"random", "greedy", "timeout"}, 5000, &steps);
            CHECK(outcome.ok);
            CHECK(game.is_over());
            CHECK(steps > 0);
            int64_t rank_sum = 0;
            for (int player = 0; player < players; ++player) {
                rank_sum += game.rank_score(player);
            }
            CHECK_EQ(rank_sum, 0);
            ++games;
        }
    }
    std::cout << "full games completed: " << games << "\n";
}

void test_state_roundtrip() {
    GameOptions options;
    options.player_count = 4;
    options.initial_hp = 150;
    options.event_option = 8; // foresee, also exercises next_card
    options.select_order = SelectOrder::Random;
    options.seed = "roundtrip";
    Game original(options);
    Game loaded = Game::deserialize_state(original.serialize_state());
    CHECK_EQ(original.serialize_state(), loaded.serialize_state());

    const std::vector<std::string> bots = {"random", "greedy", "timeout", "random"};
    int steps = 0;
    while (!original.is_over() && steps < 500) {
        const StepOutcome a = auto_step(original, bots);
        const StepOutcome b = auto_step(loaded, bots);
        CHECK(a.ok);
        CHECK(b.ok);
        if (!a.ok || !b.ok) {
            break;
        }
        ++steps;
        if (steps % 5 == 0 || original.is_over()) {
            const std::string original_state = original.serialize_state();
            const std::string loaded_state = loaded.serialize_state();
            CHECK(original_state == loaded_state);
            if (original_state != loaded_state) {
                std::cerr << "state diverged at step " << steps << "\n";
                break;
            }
        }
    }
    CHECK(original.is_over());
    CHECK(original.serialize_state() == loaded.serialize_state());
    std::cout << "state roundtrip steps=" << steps << " phase="
              << phase_key(original.phase()) << "\n";
}

void test_analysis_basics() {
    GameOptions options;
    options.player_count = 3;
    options.initial_hp = 500;
    options.event_option = 1;
    options.seed = "analysis";
    Game game(options);
    const auto candidates = enumerate_moves(game, 0);
    CHECK_EQ(candidates.size(), static_cast<std::size_t>(20));
    CHECK_EQ(candidates.front().card_id, 0);
    bool has_discard = false;
    bool has_place = false;
    for (const auto& candidate : candidates) {
        has_discard = has_discard || candidate.position == 0;
        has_place = has_place || candidate.position > 0;
        CHECK(candidate.new_total >= 0);
    }
    CHECK(has_discard);
    CHECK(has_place);
}

void test_visible_flow_and_battle() {
    GameOptions options;
    options.player_count = 2;
    options.initial_hp = 150;
    options.event_option = 1; // none
    options.select_order = SelectOrder::Sequential;
    VisibleGame game(options);
    CHECK_EQ(game.round, 1);
    CHECK(game.phase == Phase::Initial);
    CHECK_EQ(game.pool1_remaining, 56);
    CHECK_EQ(game.pool2_remaining, 52);
    CHECK(game.analyze_missing(0).size() == 1);

    const Card card(3, 1, 2);
    game.set_initial_card(0, card);
    game.set_initial_card(1, Card(4, 5, 6));
    CHECK(game.analyze_ready(0));
    CHECK_EQ(game.analyze(0).size(), static_cast<std::size_t>(20));
    game.record_action(0, 1, std::nullopt, std::nullopt);
    CHECK_EQ(game.round, 1);
    game.record_action(1, 0, std::nullopt, std::nullopt);
    CHECK_EQ(game.round, 2);
    CHECK(game.phase == Phase::Normal);
    CHECK_EQ(game.pool1_remaining, 55);

    game.set_shared_card(card);
    game.record_action(0, 2, std::nullopt, std::nullopt);
    game.record_action(1, 0, std::nullopt, std::nullopt);
    CHECK_EQ(game.round, 3);
    CHECK(game.phase == Phase::Normal);
    game.set_shared_card(card);
    game.record_action(0, 3, std::nullopt, std::nullopt);
    CHECK(!game.awaiting_battle);
    game.record_action(1, 0, std::nullopt, std::nullopt);
    CHECK(game.awaiting_battle);
    CHECK_EQ(game.players[0].board.total_score(false), static_cast<int64_t>(3));
    const auto preview = game.preview_battle({VisiblePairing{0, 1, 0}});
    CHECK(preview.valid);
    CHECK_EQ(preview.matches.size(), static_cast<std::size_t>(1));
    CHECK_EQ(preview.matches[0].loser, 1);
    CHECK_EQ(preview.matches[0].damage, 1);
    game.settle_battle_pairings({VisiblePairing{0, 1, 0}});
    CHECK_EQ(game.players[1].hp, 149);
    CHECK_EQ(game.fought_rounds, 1);
    CHECK_EQ(game.round, 4);
    CHECK(game.phase == Phase::Normal);
    CHECK(!game.awaiting_battle);
}

void test_visible_selection_out_of_order() {
    GameOptions options;
    options.player_count = 3;
    options.initial_hp = 150;
    options.event_option = 1;
    options.select_order = SelectOrder::Sequential;
    VisibleGame game(options);
    game.round = 8;
    game.phase = Phase::Selection;
    game.players[0].hp = 100;
    game.players[1].hp = 120;
    game.players[2].hp = 80;
    game.selection_order = {2, 0, 1};
    game.selection_cards = {Card(3, 1, 2), Card(4, 5, 6), Card(8, 1, 7), Card(3, 5, 2)};
    CHECK_EQ(game.selection_current_player(), 2);

    game.record_action(1, 0, std::nullopt, 3);
    CHECK_EQ(game.selection_current_player(), 2);
    CHECK(game.analyze_ready(2));
    CHECK_EQ(game.analyze(2).size(), static_cast<std::size_t>(80));
    CHECK(!game.analyze_ready(0));

    game.record_action(2, 1, std::nullopt, 0);
    CHECK_EQ(game.selection_current_player(), 0);
    CHECK(game.analyze_ready(0));
    CHECK_EQ(game.analyze(0).size(), static_cast<std::size_t>(60));

    game.record_action(0, 2, std::nullopt, 1);
    CHECK_EQ(game.round, 9);
    CHECK(game.phase == Phase::Normal);
    CHECK(game.players[2].board.card_at(1) != nullptr);
    CHECK(game.players[0].board.card_at(2) != nullptr);
    CHECK(game.players[1].board.card_at(1) == nullptr);
    CHECK(game.selection_cards.empty());
    CHECK(game.selection_records.empty());
}

void test_visible_mirror_and_import_state() {
    GameOptions options;
    options.player_count = 3;
    options.initial_hp = 150;
    options.event_option = 1;
    VisibleGame game(options);
    game.round = 3;
    game.phase = Phase::Normal;
    game.awaiting_battle = true;
    // Give player 0 a score of 3 while players 1 and 2 have no completed line.
    const Card card(3, 1, 2);
    for (int position = 1; position <= 3; ++position) {
        game.players[0].board.fill(position, card);
    }
    auto preview = game.preview_battle({
        VisiblePairing{1, 0, 2}, // player 0 is the mirror body, player 1 is solo
        VisiblePairing{1, 2, 0}, // invalid: player 1 is a real participant twice
    });
    CHECK(!preview.valid);
    preview = game.preview_battle({VisiblePairing{1, 0, 2}});
    CHECK(!preview.valid); // player 2 is still uncovered
    preview = game.preview_battle({
        VisiblePairing{0, 1, 0},
        VisiblePairing{2, 0, 2},
    });
    // Real match 0 vs 1, and solo player 2 vs mirror of player 0.
    CHECK(preview.valid);
    int damage_to_two = 0;
    for (const auto& match : preview.matches) {
        if (match.loser == 2) {
            damage_to_two = match.damage;
        }
    }
    CHECK_EQ(damage_to_two, 1);

    const std::string state = game.serialize_state();
    const VisibleGame loaded = VisibleGame::deserialize_state(state);
    CHECK(loaded.serialize_state() == state);
}

} // namespace

int main() {
    test_all_lines_and_scoring();
    test_event_pools_and_flags();
    test_initial_deal();
    test_selection_schedule();
    test_rank_and_damage();
    test_timeout_baselines();
    test_analysis_basics();
    test_visible_flow_and_battle();
    test_visible_selection_out_of_order();
    test_visible_mirror_and_import_state();
    test_full_games();
    test_state_roundtrip();
    std::cout << (g_failures == 0 ? "OK" : "FAILED") << " checks=" << g_checks
              << " failures=" << g_failures << "\n";
    return g_failures == 0 ? 0 : 1;
}
