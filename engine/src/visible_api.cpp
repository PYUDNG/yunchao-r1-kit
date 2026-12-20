#include "cloudcomb/visible_api.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "cloudcomb/game.hpp"
#include "cloudcomb/visible.hpp"

namespace cloudcomb {
namespace {

using Json = nlohmann::json;

const std::array<std::array<int, 3>, 3> kDirectionValues = {{
    {3, 4, 8},
    {1, 5, 9},
    {2, 6, 7},
}};

bool card_is_valid(const Card& card) {
    if (card.is_wild()) {
        return true;
    }
    for (int direction = 0; direction < 3; ++direction) {
        const auto& values = kDirectionValues[static_cast<std::size_t>(direction)];
        if (std::find(values.begin(), values.end(), card.point(direction)) == values.end()) {
            return false;
        }
    }
    return true;
}

Json card_json(const Card& card) {
    return Json::array({card.points[0], card.points[1], card.points[2]});
}

Json optional_card_json(const std::optional<Card>& card) {
    return card.has_value() ? card_json(*card) : Json(nullptr);
}

Card card_from_json(const Json& value) {
    if (!value.is_array() || value.size() != 3) {
        throw std::invalid_argument("卡牌数据必须是长度为 3 的数组");
    }
    Card card(value.at(0).get<int>(), value.at(1).get<int>(), value.at(2).get<int>());
    if (!card_is_valid(card)) {
        throw std::invalid_argument("卡牌数字不属于对应的三个方向");
    }
    return card;
}

std::optional<Card> optional_card_from_json(const Json& value) {
    if (value.is_null()) {
        return std::nullopt;
    }
    return card_from_json(value);
}

const char* direction_key(Direction direction) {
    switch (direction) {
        case Direction::TopLeft: return "backslash";
        case Direction::Vertical: return "vertical";
        case Direction::TopRight: return "slash";
    }
    return "unknown";
}

const char* direction_symbol(Direction direction) {
    switch (direction) {
        case Direction::TopLeft: return "\\";
        case Direction::Vertical: return "|";
        case Direction::TopRight: return "/";
    }
    return "?";
}

SelectOrder parse_select_order(const Json& value) {
    if (value.is_string()) {
        const std::string text = value.get<std::string>();
        if (text == "sequential" || text == "顺位" || text == "顺序") {
            return SelectOrder::Sequential;
        }
        if (text == "random" || text == "随机") {
            return SelectOrder::Random;
        }
        throw std::invalid_argument("未知的选牌顺序: " + text);
    }
    const int number = value.get<int>();
    if (number == 0) return SelectOrder::Random;
    if (number == 1) return SelectOrder::Sequential;
    throw std::invalid_argument("选牌顺序必须是 0 或 1");
}

ScoreMode parse_score_mode(const Json& value) {
    if (value.is_string()) {
        const std::string text = value.get<std::string>();
        if (text == "rank" || text == "排名") return ScoreMode::Rank;
        if (text == "score" || text == "分数") return ScoreMode::Score;
        throw std::invalid_argument("未知的计分方式: " + text);
    }
    const int number = value.get<int>();
    if (number == 0) return ScoreMode::Rank;
    if (number == 1) return ScoreMode::Score;
    throw std::invalid_argument("计分方式必须是 0 或 1");
}

int parse_event_option(const Json& value) {
    int option = 0;
    if (value.is_string()) {
        if (!parse_event_key(value.get<std::string>(), &option)) {
            throw std::invalid_argument("未知的事件: " + value.get<std::string>());
        }
    } else if (value.is_number_integer()) {
        option = value.get<int>();
        if (option < 0 || option > 9) {
            throw std::invalid_argument("事件选项必须在 0~9 之间");
        }
    } else {
        throw std::invalid_argument("事件必须是字符串或 0~9 的整数");
    }
    if (option == 0) {
        throw std::invalid_argument("可见局面必须使用已确定的实际事件，不能使用随机事件");
    }
    return option;
}

GameOptions parse_options(const Json& request) {
    GameOptions options;
    options.player_count = request.value("players", 2);
    options.initial_hp = request.value("initial_hp", 150);
    options.event_option = request.contains("event") ? parse_event_option(request.at("event"))
                                                     : 1;
    if (request.contains("select_order")) {
        options.select_order = parse_select_order(request.at("select_order"));
    }
    if (request.contains("score_mode")) {
        options.score_mode = parse_score_mode(request.at("score_mode"));
    }
    if (options.player_count < 2 || options.player_count > 8) {
        throw std::invalid_argument("玩家数量必须在 2~8 之间");
    }
    if (options.initial_hp < 50 || options.initial_hp > 1000) {
        throw std::invalid_argument("初始血量必须在 50~1000 之间");
    }
    return options;
}

VisibleGame game_from_request(const Json& request) {
    if (!request.contains("state")) {
        throw std::invalid_argument("需要 state");
    }
    const auto& state = request.at("state");
    if (state.is_string()) {
        return VisibleGame::deserialize_state(state.get<std::string>());
    }
    if (state.is_object()) {
        return VisibleGame::deserialize_state(state.dump());
    }
    throw std::invalid_argument("state 必须是状态字符串或对象");
}

Json error_response(const std::string& message) {
    return Json{{"ok", false}, {"error", message}};
}

Json direction_candidate_json(const DirectionCandidateInfo& info) {
    return Json{
        {"line_index", info.line_index},
        {"line_length", info.line_length},
        {"filled_before", info.filled_before},
        {"filled_after", info.filled_after},
        {"value_counts_before", info.value_counts_before},
        {"value_counts_after", info.value_counts_after},
        {"wild_before", info.wild_before},
        {"wild_after", info.wild_after},
        {"card_value", info.card_value},
        {"matched_before", info.matched_before},
        {"matched_after", info.matched_after},
        {"compatible_before", info.compatible_before},
        {"compatible_after", info.compatible_after},
        {"complete_before", info.complete_before},
        {"complete_after", info.complete_after},
        {"newly_complete", info.newly_complete},
        {"breaks", info.breaks},
        {"all_wild_partial", info.all_wild_partial},
        {"remaining", info.remaining},
        {"full_line_score", info.full_line_score},
    };
}

Json candidate_json(const MoveCandidate& candidate, const Card* card,
                    const std::optional<int>& original_index) {
    Json item = {
        {"card_id", candidate.card_id},
        {"position", candidate.position},
        {"discard", candidate.discard},
        {"new_total", candidate.new_total},
        {"delta", candidate.delta},
        {"new_base", candidate.new_base},
        {"new_bonus", candidate.new_bonus},
        {"line_count", candidate.line_count},
        {"potential", candidate.potential},
        {"potential_before", candidate.potential_before},
        {"potential_delta", candidate.potential_delta},
        {"value_potential_before", candidate.value_potential_before},
        {"value_potential_after", candidate.value_potential_after},
        {"value_potential_delta", candidate.value_potential_delta},
        {"filled_count", candidate.filled_count},
        {"target_empty", candidate.target_empty},
        {"recommended", false},
    };
    Json directions = Json::object();
    for (int direction_index = 0; direction_index < 3; ++direction_index) {
        directions[direction_key(static_cast<Direction>(direction_index))] =
            direction_candidate_json(
                candidate.directions[static_cast<std::size_t>(direction_index)]);
    }
    item["directions"] = directions;
    if (card != nullptr) {
        item["card"] = card_json(*card);
    }
    if (original_index.has_value()) {
        item["card_index"] = *original_index;
    }
    return item;
}

std::vector<VisiblePlayerState> display_players(const VisibleGame& game) {
    std::vector<VisiblePlayerState> players = game.players;
    if (game.phase != Phase::Selection) {
        return players;
    }
    for (const int player : game.selection_prefix_players()) {
        const auto found = std::find_if(
            game.selection_records.begin(), game.selection_records.end(),
            [player](const VisibleSelectionRecord& record) {
                return record.player == player;
            });
        if (found == game.selection_records.end() || found->position == 0) {
            continue;
        }
        players[static_cast<std::size_t>(player)].board.fill(
            found->position,
            game.selection_cards[static_cast<std::size_t>(found->card_index)]);
    }
    return players;
}

Json player_json(const VisiblePlayerState& state, int player, SpecialEvent event,
                 int64_t rank_score, bool game_over, ScoreMode score_mode) {
    const bool valuable_one = has_valuable_one(event);
    const BoardBreakdown breakdown = state.board.breakdown(valuable_one);
    Json board = Json::array();
    for (int position = 1; position <= 19; ++position) {
        board.push_back(optional_card_json(state.board.card_at(position)
                                              ? std::optional<Card>(*state.board.card_at(position))
                                              : std::nullopt));
    }
    Json completed_lines = Json::array();
    Json line_details = Json::array();
    Json line_counts = Json::array();
    for (const auto& line : breakdown.lines) {
        if (line.complete) {
            completed_lines.push_back(line.index);
        }
        line_details.push_back({
            {"index", line.index},
            {"direction", direction_key(line.direction)},
            {"length", line.positions.size()},
            {"filled", line.filled},
            {"compatible", line.compatible},
            {"complete", line.complete},
            {"matched_value", line.matched_value},
            {"score", line.score},
            {"complete_one", line.complete_one},
        });
        const LineState line_state = state.board.line_state(line.index);
        line_counts.push_back(Json::array({
            line_state.value_counts[0],
            line_state.value_counts[1],
            line_state.value_counts[2],
            line_state.wild_count,
        }));
    }
    int64_t game_score = 0;
    if (score_mode == ScoreMode::Score) {
        game_score = breakdown.total_score;
    } else if (game_over) {
        game_score = rank_score;
    }
    return Json{
        {"id", player},
        {"number", player + 1},
        {"hp", state.hp},
        {"alive", state.out_round == 0},
        {"out_round", state.out_round},
        {"never_lost", state.never_lost},
        {"base_score", breakdown.base_score},
        {"valuable_one_bonus", breakdown.valuable_one_bonus},
        {"total_score", breakdown.total_score},
        {"rank_score", rank_score},
        {"game_score", game_score},
        {"filled_count", state.board.filled_count()},
        {"board", board},
        {"line_count", breakdown.line_count},
        {"completed_lines", completed_lines},
        {"line_details", line_details},
        {"line_counts", line_counts},
    };
}

Json visible_view_json(const VisibleGame& game) {
    Json view;
    view["version"] = 1;
    view["phase"] = phase_key(game.phase);
    view["phase_name"] = phase_display_name(game.phase);
    view["round"] = game.round;
    view["alive"] = game.alive_count();
    view["game_over"] = game.phase == Phase::GameOver;
    view["damage_rate"] = game.damage_rate;
    view["fought_rounds"] = game.fought_rounds;
    view["pool1_remaining"] = game.pool1_remaining;
    view["pool1_total"] = pool1_total(game.event);
    view["pool2_remaining"] = game.pool2_remaining;
    view["pool2_total"] = pool2_total(game.event);
    view["event"] = {
        {"key", event_key(game.event)},
        {"name", event_display_name(game.event)},
        {"description", event_description(game.event)},
    };
    view["options"] = {
        {"players", game.options.player_count},
        {"initial_hp", game.options.initial_hp},
        {"event_option", game.options.event_option},
        {"select_order", static_cast<int>(game.options.select_order)},
        {"score_mode", static_cast<int>(game.options.score_mode)},
        {"seed", ""},
    };
    view["shared_card"] = optional_card_json(game.shared_card);
    view["next_card"] = optional_card_json(game.next_card);
    Json initial_cards = Json::array();
    for (const auto& card : game.initial_cards) {
        initial_cards.push_back(optional_card_json(card));
    }
    view["initial_cards"] = initial_cards;

    const auto remaining_cards = game.selection_remaining_cards();
    Json selection_cards = Json::array();
    for (const auto& card : remaining_cards) {
        selection_cards.push_back(card_json(card));
    }
    view["selection_cards"] = selection_cards;
    view["selection_current"] = game.selection_current_player();
    view["selection_remaining"] = game.selection_remaining_players();
    view["selection_order"] = game.selection_order;
    Json selection_all_cards = Json::array();
    for (const auto& card : game.selection_cards) {
        selection_all_cards.push_back(card_json(card));
    }
    view["selection_all_cards"] = selection_all_cards;
    view["selection_remaining_indices"] = game.selection_remaining_indices();
    view["selection_available_indices"] = game.selection_available_indices();
    Json records = Json::array();
    for (const auto& record : game.selection_records) {
        records.push_back({
            {"player", record.player},
            {"card_index", record.card_index},
            {"position", record.position},
        });
    }
    view["selection_records"] = records;
    Json pending = Json::array();
    for (const auto& action : game.pending_actions) {
        pending.push_back({
            {"player", action.player},
            {"position", action.position},
            {"card", optional_card_json(action.card)},
        });
    }
    view["pending_actions"] = pending;
    view["awaiting_battle"] = game.awaiting_battle;
    view["round_stage"] = game.phase == Phase::GameOver
                              ? "game_over"
                              : game.awaiting_battle
                                    ? "awaiting_battle"
                                    : phase_key(game.phase);
    view["assumptions"] = game.assumptions;

    Json lines = Json::array();
    int line_index = 0;
    for (const auto& line : all_lines()) {
        lines.push_back({
            {"index", line_index++},
            {"direction", direction_key(line.direction)},
            {"symbol", direction_symbol(line.direction)},
            {"positions", line.positions},
        });
    }
    view["lines"] = lines;

    std::vector<int> out_rounds;
    out_rounds.reserve(game.players.size());
    for (const auto& player : game.players) {
        out_rounds.push_back(player.out_round);
    }
    const auto rank_scores = rank_scores_from_out_rounds(out_rounds);
    const auto players = display_players(game);
    Json player_list = Json::array();
    for (int player = 0; player < game.options.player_count; ++player) {
        player_list.push_back(player_json(
            players[static_cast<std::size_t>(player)], player, game.event,
            rank_scores[static_cast<std::size_t>(player)], game.phase == Phase::GameOver,
            game.options.score_mode));
    }
    view["players"] = player_list;
    return view;
}

Json make_response(const VisibleGame& game) {
    return Json{
        {"ok", true},
        {"state", game.serialize_state()},
        {"view", visible_view_json(game)},
    };
}

Json handle_new(const Json& request) {
    VisibleGame game(parse_options(request));
    return make_response(game);
}

void add_assumption(VisibleGame* game, const std::string& text) {
    if (std::find(game->assumptions.begin(), game->assumptions.end(), text) ==
        game->assumptions.end()) {
        game->assumptions.push_back(text);
    }
}

std::vector<int> compute_selection_order(const VisibleGame& game) {
    std::vector<int> order;
    for (int player = 0; player < game.options.player_count; ++player) {
        if (game.is_alive(player)) {
            order.push_back(player);
        }
    }
    std::sort(order.begin(), order.end(), [&game](int left, int right) {
        const auto& a = game.players[static_cast<std::size_t>(left)];
        const auto& b = game.players[static_cast<std::size_t>(right)];
        const int64_t a_score = a.board.total_score(has_valuable_one(game.event));
        const int64_t b_score = b.board.total_score(has_valuable_one(game.event));
        return std::make_tuple(a.hp, a_score, left) <
               std::make_tuple(b.hp, b_score, right);
    });
    return order;
}

void consume_pool2_for_import(int count, int* remaining, int cycle_total) {
    const int cycle = std::max(cycle_total, 1);
    for (int index = 0; index < count; ++index) {
        if (*remaining <= 0) {
            *remaining = cycle;
        }
        --*remaining;
    }
}

Json handle_import(const Json& request) {
    const GameOptions options = parse_options(request);
    VisibleGame game(options);
    game.round = request.value("round", 1);
    if (game.round < 1) {
        throw std::invalid_argument("回合号必须大于等于 1");
    }
    const Phase expected = game.round == 1
                               ? Phase::Initial
                               : Game::is_selection_round(game.round) ? Phase::Selection
                                                                      : Phase::Normal;
    Phase phase = expected;
    if (request.contains("phase")) {
        const std::string key = request.at("phase").get<std::string>();
        if (key == "initial") phase = Phase::Initial;
        else if (key == "normal") phase = Phase::Normal;
        else if (key == "selection") phase = Phase::Selection;
        else if (key == "game_over") phase = Phase::GameOver;
        else throw std::invalid_argument("未知的阶段: " + key);
        if (phase != expected && phase != Phase::GameOver) {
            throw std::invalid_argument("阶段与回合号不一致");
        }
    }
    game.phase = phase;

    game.players.assign(static_cast<std::size_t>(options.player_count),
                        VisiblePlayerState{});
    if (request.contains("players_data")) {
        const auto& list = request.at("players_data");
        if (!list.is_array() ||
            static_cast<int>(list.size()) != options.player_count) {
            throw std::invalid_argument("players_data 必须包含每名玩家的信息");
        }
        for (int player = 0; player < options.player_count; ++player) {
            const auto& item = list.at(static_cast<std::size_t>(player));
            auto& state = game.players[static_cast<std::size_t>(player)];
            state.hp = item.value("hp", options.initial_hp);
            const bool alive = item.value("alive", item.value("out_round", 0) == 0);
            state.out_round = item.value("out_round", 0);
            if (!alive && state.out_round == 0) {
                state.out_round = std::max(1, game.round - 1);
                add_assumption(&game, "已淘汰玩家的淘汰回合未提供，按上一回合假设");
            }
            if (alive) {
                state.out_round = 0;
            }
            if (alive && state.hp <= 0) {
                throw std::invalid_argument("存活玩家的血量必须大于 0");
            }
            state.never_lost = item.value("never_lost", state.hp >= options.initial_hp);
            if (!item.contains("never_lost") && state.hp < options.initial_hp) {
                add_assumption(&game, "玩家是否曾经战败按当前血量假设");
            }
            if (item.contains("board")) {
                const auto& board = item.at("board");
                if (!board.is_array() || board.size() != 19) {
                    throw std::invalid_argument("棋盘必须是长度为 19 的数组");
                }
                for (int position = 1; position <= 19; ++position) {
                    const auto card = optional_card_from_json(
                        board.at(static_cast<std::size_t>(position - 1)));
                    if (card.has_value()) {
                        state.board.fill(position, *card);
                    }
                }
            }
        }
    } else {
        for (auto& state : game.players) {
            state.hp = options.initial_hp;
            state.never_lost = true;
            state.out_round = 0;
        }
    }

    if (request.contains("fought_rounds")) {
        game.fought_rounds = request.at("fought_rounds").get<int>();
    } else {
        int fought = 0;
        for (int round = 3; round < game.round; ++round) {
            if (!Game::is_selection_round(round)) {
                ++fought;
            }
        }
        game.fought_rounds = fought;
        add_assumption(&game, "战斗倍率按回合号和历史满员对战推算");
    }
    game.damage_rate = damage_rate_for(options.player_count, game.fought_rounds);

    if (request.contains("pool1_remaining")) {
        game.pool1_remaining = request.at("pool1_remaining").get<int>();
    } else {
        int consumed = 0;
        const int upper = game.phase == Phase::Normal ? game.round : game.round - 1;
        for (int round = 2; round <= upper; ++round) {
            if (!Game::is_selection_round(round)) {
                ++consumed;
            }
        }
        game.pool1_remaining = std::max(0, pool1_total(game.event) - consumed);
        add_assumption(&game, "卡池1剩余数量按回合数推算");
    }

    if (request.contains("pool2_remaining")) {
        game.pool2_remaining = request.at("pool2_remaining").get<int>();
        game.pool2_cycle_total = request.value("pool2_cycle_total",
                                               pool2_total(game.event));
    } else {
        const int total = pool2_total(game.event);
        int cycle = total;
        int remaining = total;
        if (!has_windfall(game.event)) {
            const int draw_count =
                std::min(std::max(3 * options.player_count, options.player_count + 6), total);
            cycle = total + (draw_count - options.player_count);
            remaining = total - options.player_count;
        }
        const int alive = game.alive_count();
        for (int round = 8; round < game.round; round += 7) {
            consume_pool2_for_import(options.player_count + 1, &remaining, cycle);
        }
        if (game.phase == Phase::Selection) {
            consume_pool2_for_import(alive + 1, &remaining, cycle);
        }
        game.pool2_cycle_total = cycle;
        game.pool2_remaining = remaining;
        add_assumption(&game, "卡池2剩余数量按历史满员选秀假设");
    }

    game.initial_cards.assign(static_cast<std::size_t>(options.player_count), std::nullopt);
    if (game.phase == Phase::Initial) {
        if (has_windfall(game.event)) {
            for (auto& card : game.initial_cards) {
                card = Card();
            }
        }
        if (request.contains("initial_cards")) {
            const auto& cards = request.at("initial_cards");
            if (!cards.is_array() ||
                static_cast<int>(cards.size()) != options.player_count) {
                throw std::invalid_argument("initial_cards 必须包含每名玩家的信息");
            }
            for (int player = 0; player < options.player_count; ++player) {
                game.initial_cards[static_cast<std::size_t>(player)] =
                    optional_card_from_json(cards.at(static_cast<std::size_t>(player)));
            }
        }
    }

    game.shared_card.reset();
    game.next_card.reset();
    if (game.phase == Phase::Normal) {
        if (request.contains("shared_card")) {
            game.shared_card = optional_card_from_json(request.at("shared_card"));
        }
        if (request.contains("next_card")) {
            game.next_card = optional_card_from_json(request.at("next_card"));
            if (game.next_card.has_value() && !has_foresee(game.event)) {
                throw std::invalid_argument("当前事件不会公布下一张牌");
            }
        }
    }

    game.selection_cards.clear();
    game.selection_order.clear();
    game.selection_records.clear();
    if (game.phase == Phase::Selection) {
        if (request.contains("selection_cards") && !request.at("selection_cards").is_null()) {
            const auto& cards = request.at("selection_cards");
            if (!cards.is_array()) {
                throw std::invalid_argument("selection_cards 必须是数组");
            }
            std::vector<Card> parsed;
            for (const auto& item : cards) {
                parsed.push_back(card_from_json(item));
            }
            game.selection_cards = parsed;
        }
        if (request.contains("selection_order") && !request.at("selection_order").is_null()) {
            game.selection_order = request.at("selection_order").get<std::vector<int>>();
        } else if (options.select_order == SelectOrder::Sequential) {
            game.selection_order = compute_selection_order(game);
        }
        std::set<int> seen;
        for (const int player : game.selection_order) {
            if (!game.is_alive(player)) {
                throw std::invalid_argument("选秀顺序中包含无效或已淘汰的玩家");
            }
            if (!seen.insert(player).second) {
                throw std::invalid_argument("选秀顺序中不能重复出现同一名玩家");
            }
        }
        if (!game.selection_cards.empty()) {
            const int expected_count =
                game.selection_order.empty() ? game.alive_count() + 1
                                             : static_cast<int>(game.selection_order.size()) + 1;
            if (static_cast<int>(game.selection_cards.size()) > expected_count) {
                throw std::invalid_argument("选秀可选牌不能超过待选玩家数加 1");
            }
        }
    }

    game.pending_actions.clear();
    game.awaiting_battle = false;
    if (game.alive_count() <= 1) {
        game.phase = Phase::GameOver;
    }
    if (game.round > 1) {
        add_assumption(&game, "从第 " + std::to_string(game.round) +
                                  " 回合开始记录，之前的行动未包含在工具中");
    }
    return make_response(game);
}

Json handle_view(const Json& request) {
    const VisibleGame game = game_from_request(request);
    return make_response(game);
}

Json handle_analyze(const Json& request) {
    const VisibleGame game = game_from_request(request);
    if (!request.contains("player") || !request.at("player").is_number_integer()) {
        throw std::invalid_argument("需要 player");
    }
    const int player = request.at("player").get<int>();
    if (player < 0 || player >= game.options.player_count) {
        throw std::invalid_argument("玩家编号无效");
    }
    const auto missing = game.analyze_missing(player);
    Json response;
    response["ok"] = true;
    response["player"] = player;
    response["phase"] = phase_key(game.phase);
    response["round"] = game.round;
    response["view"] = visible_view_json(game);
    if (!missing.empty()) {
        response["ready"] = false;
        response["reason"] = missing.front();
        response["missing"] = missing;
        return response;
    }
    const auto candidates = game.analyze(player);
    const bool selection = game.phase == Phase::Selection;
    const auto remaining_indices = selection ? game.selection_remaining_indices()
                                             : std::vector<int>{};
    Json list = Json::array();
    for (const auto& candidate : candidates) {
        const Card* card = nullptr;
        std::optional<int> original_index;
        if (selection) {
            const int remaining_index = candidate.card_id - 1;
            if (remaining_index < 0 ||
                remaining_index >= static_cast<int>(remaining_indices.size())) {
                throw std::logic_error("选秀候选编号无效");
            }
            const int index = remaining_indices[static_cast<std::size_t>(remaining_index)];
            original_index = index;
            card = &game.selection_cards[static_cast<std::size_t>(index)];
        } else if (!game.shared_card.has_value()) {
            card = game.initial_cards[static_cast<std::size_t>(player)].has_value()
                       ? &*game.initial_cards[static_cast<std::size_t>(player)]
                       : nullptr;
        } else {
            card = &*game.shared_card;
        }
        list.push_back(candidate_json(candidate, card, original_index));
    }
    response["ready"] = true;
    response["candidates"] = list;
    return response;
}

std::vector<VisiblePairing> parse_pairings(const Json& request) {
    if (!request.contains("pairings") || !request.at("pairings").is_array()) {
        throw std::invalid_argument("需要 pairings 数组");
    }
    std::vector<VisiblePairing> pairings;
    for (const auto& item : request.at("pairings")) {
        if (!item.is_object()) {
            throw std::invalid_argument("配对必须是对象");
        }
        VisiblePairing pairing;
        pairing.a = item.at("a").get<int>();
        pairing.b = item.at("b").get<int>();
        if (item.contains("mirror") && !item.at("mirror").is_null()) {
            const auto& mirror = item.at("mirror");
            if (mirror.is_string()) {
                const std::string text = mirror.get<std::string>();
                if (text == "a" || text == "1") {
                    pairing.mirror = 1;
                } else if (text == "b" || text == "2") {
                    pairing.mirror = 2;
                } else if (text == "none" || text.empty()) {
                    pairing.mirror = 0;
                } else {
                    throw std::invalid_argument("mirror 只能是 a、b 或空");
                }
            } else {
                pairing.mirror = mirror.get<int>();
            }
        }
        pairings.push_back(pairing);
    }
    return pairings;
}

Json preview_json(const VisibleBattlePreview& preview) {
    Json matches = Json::array();
    for (const auto& match : preview.matches) {
        matches.push_back({
            {"a", match.a},
            {"b", match.b},
            {"mirror", match.mirror},
            {"loser", match.loser},
            {"damage", match.damage},
            {"score_a", match.score_a},
            {"score_b", match.score_b},
        });
    }
    Json after = Json::array();
    for (const int hp : preview.hp_after) {
        after.push_back(hp);
    }
    Json damage = Json::array();
    for (const int value : preview.damage_by_player) {
        damage.push_back(value);
    }
    return Json{
        {"valid", preview.valid},
        {"errors", preview.errors},
        {"matches", matches},
        {"hp_after", after},
        {"damage_by_player", damage},
    };
}

Json handle_preview_battle(const Json& request) {
    const VisibleGame game = game_from_request(request);
    if (!game.awaiting_battle) {
        throw std::invalid_argument("只有本轮行动全部记录后才能结算对战");
    }
    const auto pairings = parse_pairings(request);
    const auto preview = game.preview_battle(pairings);
    Json response;
    response["ok"] = true;
    response["preview"] = preview_json(preview);
    Json mismatches = Json::array();
    if (request.contains("observed_damage")) {
        const auto& observed = request.at("observed_damage");
        for (int player = 0; player < game.options.player_count; ++player) {
            const std::string key = std::to_string(player);
            if (observed.is_object() && observed.contains(key)) {
                const int value = observed.at(key).get<int>();
                const int expected = preview.damage_by_player[static_cast<std::size_t>(player)];
                if (value != expected) {
                    mismatches.push_back({
                        {"player", player},
                        {"expected", expected},
                        {"observed", value},
                    });
                }
            }
        }
    }
    response["mismatches"] = mismatches;
    return response;
}

std::map<int, int> parse_player_values(const Json& value) {
    if (!value.is_object()) {
        throw std::invalid_argument("血量/扣血数据必须是玩家编号到整数的对象");
    }
    std::map<int, int> result;
    for (auto it = value.begin(); it != value.end(); ++it) {
        int player = 0;
        try {
            player = std::stoi(it.key());
        } catch (const std::exception&) {
            throw std::invalid_argument("玩家编号无效: " + it.key());
        }
        if (!it.value().is_number_integer()) {
            throw std::invalid_argument("血量/扣血必须是整数");
        }
        result[player] = it.value().get<int>();
    }
    return result;
}

Json handle_settle_battle(const Json& request) {
    VisibleGame game = game_from_request(request);
    if (!game.awaiting_battle) {
        throw std::invalid_argument("只有本轮行动全部记录后才能结算对战");
    }
    const std::string mode = request.value("mode", std::string("hp"));
    if (mode == "hp") {
        if (!request.contains("hp")) {
            throw std::invalid_argument("需要 hp");
        }
        game.settle_battle_hp(parse_player_values(request.at("hp")));
    } else if (mode == "damage") {
        if (!request.contains("damage")) {
            throw std::invalid_argument("需要 damage");
        }
        std::map<int, int> hp;
        const auto damage = parse_player_values(request.at("damage"));
        for (const auto& [player, value] : damage) {
            if (!game.is_alive(player)) {
                throw std::invalid_argument("不能修改已淘汰玩家的血量");
            }
            if (value < 0) {
                throw std::invalid_argument("扣血不能为负数");
            }
            hp[player] = game.players[static_cast<std::size_t>(player)].hp - value;
            if (value > 0) {
                game.players[static_cast<std::size_t>(player)].never_lost = false;
            }
        }
        game.settle_battle_hp(hp);
    } else if (mode == "pairings") {
        game.settle_battle_pairings(parse_pairings(request));
    } else {
        throw std::invalid_argument("未知的结算方式: " + mode);
    }
    return make_response(game);
}

Json handle_set_shared_card(const Json& request) {
    VisibleGame game = game_from_request(request);
    game.set_shared_card(card_from_json(request.at("card")));
    return make_response(game);
}

Json handle_set_initial_card(const Json& request) {
    VisibleGame game = game_from_request(request);
    game.set_initial_card(request.at("player").get<int>(),
                          card_from_json(request.at("card")));
    return make_response(game);
}

Json handle_set_next_card(const Json& request) {
    VisibleGame game = game_from_request(request);
    game.set_next_card(optional_card_from_json(request.at("card")));
    return make_response(game);
}

Json handle_set_selection_cards(const Json& request) {
    VisibleGame game = game_from_request(request);
    if (!request.contains("cards") || !request.at("cards").is_array()) {
        throw std::invalid_argument("需要 cards 数组");
    }
    std::vector<Card> cards;
    for (const auto& item : request.at("cards")) {
        cards.push_back(card_from_json(item));
    }
    game.set_selection_cards(cards);
    return make_response(game);
}

Json handle_set_selection_order(const Json& request) {
    VisibleGame game = game_from_request(request);
    game.set_selection_order(request.at("order").get<std::vector<int>>());
    return make_response(game);
}

Json handle_record_action(const Json& request) {
    VisibleGame game = game_from_request(request);
    const int player = request.at("player").get<int>();
    const int position = request.at("position").get<int>();
    std::optional<Card> card;
    if (request.contains("card") && !request.at("card").is_null()) {
        card = card_from_json(request.at("card"));
    }
    std::optional<int> card_index;
    if (request.contains("card_index") && !request.at("card_index").is_null()) {
        card_index = request.at("card_index").get<int>();
    }
    game.record_action(player, position, card, card_index);
    return make_response(game);
}

} // namespace

Json handle_visible_command(const std::string& command, const Json& request) {
    try {
        if (command == "visible_new") return handle_new(request);
        if (command == "visible_import") return handle_import(request);
        if (command == "visible_view") return handle_view(request);
        if (command == "visible_analyze") return handle_analyze(request);
        if (command == "visible_set_shared_card") return handle_set_shared_card(request);
        if (command == "visible_set_initial_card") return handle_set_initial_card(request);
        if (command == "visible_set_next_card") return handle_set_next_card(request);
        if (command == "visible_set_selection_cards") return handle_set_selection_cards(request);
        if (command == "visible_set_selection_order") return handle_set_selection_order(request);
        if (command == "visible_record_action") return handle_record_action(request);
        if (command == "visible_preview_battle") return handle_preview_battle(request);
        if (command == "visible_settle_battle") return handle_settle_battle(request);
        return error_response("未知命令: " + command);
    } catch (const std::exception& error) {
        return error_response(error.what());
    }
}

} // namespace cloudcomb
