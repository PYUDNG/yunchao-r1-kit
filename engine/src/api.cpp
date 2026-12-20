#include "cloudcomb/api.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cloudcomb/bot.hpp"
#include "cloudcomb/game.hpp"
#include "cloudcomb/visible_api.hpp"

namespace cloudcomb {
namespace {

using nlohmann::json;
using Json = nlohmann::json;

std::string direction_key(Direction direction) {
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
    return Card(value.at(0).get<int>(), value.at(1).get<int>(), value.at(2).get<int>());
}

std::optional<Card> optional_card_from_json(const Json& value) {
    if (value.is_null()) {
        return std::nullopt;
    }
    return card_from_json(value);
}

int parse_event_option(const Json& value) {
    if (value.is_string()) {
        int option = 0;
        if (!parse_event_key(value.get<std::string>(), &option)) {
            throw std::invalid_argument("未知的事件: " + value.get<std::string>());
        }
        return option;
    }
    if (value.is_number_integer()) {
        const int option = value.get<int>();
        if (option < 0 || option > 9) {
            throw std::invalid_argument("事件选项必须在 0~9 之间");
        }
        return option;
    }
    throw std::invalid_argument("事件必须是字符串或 0~9 的整数");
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

GameOptions parse_game_options(const Json& request) {
    GameOptions options;
    options.player_count = request.value("players", 2);
    options.initial_hp = request.value("initial_hp", 150);
    if (request.contains("event")) {
        options.event_option = parse_event_option(request.at("event"));
    }
    if (request.contains("select_order")) {
        options.select_order = parse_select_order(request.at("select_order"));
    }
    if (request.contains("score_mode")) {
        options.score_mode = parse_score_mode(request.at("score_mode"));
    }
    options.seed = request.value("seed", std::string());
    if (options.player_count < 2 || options.player_count > 8) {
        throw std::invalid_argument("玩家数量必须在 2~8 之间");
    }
    if (options.initial_hp < 50 || options.initial_hp > 1000) {
        throw std::invalid_argument("初始血量必须在 50~1000 之间");
    }
    if (options.event_option < 0 || options.event_option > 9) {
        throw std::invalid_argument("事件选项必须在 0~9 之间");
    }
    return options;
}

std::vector<std::string> parse_bots(const Json& request, int player_count) {
    std::vector<std::string> bots;
    if (request.contains("bots")) {
        const auto& list = request.at("bots");
        if (!list.is_array()) {
            throw std::invalid_argument("bots 必须是数组");
        }
        for (const auto& item : list) {
            if (!item.is_string()) {
                throw std::invalid_argument("bots 的每一项必须是字符串");
            }
            bots.push_back(normalize_bot_name(item.get<std::string>()));
        }
    } else if (request.contains("bot")) {
        const std::string name = normalize_bot_name(request.at("bot").get<std::string>());
        bots.assign(static_cast<std::size_t>(player_count), name);
    }
    if (static_cast<int>(bots.size()) < player_count) {
        bots.resize(static_cast<std::size_t>(player_count), "random");
    }
    if (static_cast<int>(bots.size()) > player_count) {
        bots.resize(static_cast<std::size_t>(player_count));
    }
    return bots;
}

std::vector<Action> parse_actions(const Json& request) {
    std::vector<Action> actions;
    if (!request.contains("actions") || !request.at("actions").is_array()) {
        throw std::invalid_argument("需要 actions 数组");
    }
    for (const auto& item : request.at("actions")) {
        if (!item.is_object()) {
            throw std::invalid_argument("actions 的每一项必须是对象");
        }
        Action action;
        action.player = item.at("player").get<int>();
        action.position = item.at("position").get<int>();
        action.card = item.value("card", 0);
        actions.push_back(action);
    }
    return actions;
}

std::string state_text(const Json& request) {
    if (!request.contains("state")) {
        throw std::invalid_argument("需要 state");
    }
    const auto& state = request.at("state");
    if (state.is_string()) {
        return state.get<std::string>();
    }
    if (state.is_object()) {
        return state.dump();
    }
    throw std::invalid_argument("state 必须是状态字符串或对象");
}

Game game_from_request(const Json& request) {
    return Game::deserialize_state(state_text(request));
}

Json error_response(const std::string& message) {
    return Json{{"ok", false}, {"error", message}};
}

Json view_json(const Game& game) {
    Json view;
    view["version"] = 1;
    view["phase"] = phase_key(game.phase());
    view["phase_name"] = phase_display_name(game.phase());
    view["round"] = game.round();
    view["alive"] = game.alive();
    view["game_over"] = game.is_over();
    view["damage_rate"] = game.damage_rate();
    view["fought_rounds"] = game.fought_rounds();
    view["pool1_remaining"] = game.pool1_remaining();
    view["pool1_total"] = game.pool1_initial_total();
    view["pool2_remaining"] = game.pool2_remaining();
    view["pool2_total"] = game.pool2_initial_total();
    const auto remaining_counts = [](const std::vector<Card>& pool, std::size_t pos) {
        std::vector<int> counts(kCardTypeCount, 0);
        for (std::size_t index = pos; index < pool.size(); ++index) {
            ++counts.at(static_cast<std::size_t>(card_type_index(pool[index])));
        }
        return counts;
    };
    view["pool1_remaining_counts"] = remaining_counts(game.pool1(), game.pool1_pos());
    view["pool2_remaining_counts"] = remaining_counts(game.pool2(), game.pool2_pos());

    const SpecialEvent event = game.event();
    view["event"] = {
        {"key", event_key(event)},
        {"name", event_display_name(event)},
        {"description", event_description(event)},
    };
    view["options"] = {
        {"players", game.options().player_count},
        {"initial_hp", game.options().initial_hp},
        {"event_option", game.options().event_option},
        {"select_order", static_cast<int>(game.options().select_order)},
        {"score_mode", static_cast<int>(game.options().score_mode)},
        {"seed", game.options().seed},
    };

    view["shared_card"] = optional_card_json(game.shared_card());
    view["next_card"] = optional_card_json(game.next_card());

    Json initial_cards = Json::array();
    for (int player = 0; player < game.options().player_count; ++player) {
        initial_cards.push_back(optional_card_json(game.initial_card(player)));
    }
    view["initial_cards"] = initial_cards;

    Json selection_cards = Json::array();
    for (const auto& card : game.selection_cards()) {
        selection_cards.push_back(card_json(card));
    }
    view["selection_cards"] = selection_cards;
    Json selection_all_cards = Json::array();
    for (const auto& card : game.selection_drawn_cards()) {
        selection_all_cards.push_back(card_json(card));
    }
    view["selection_all_cards"] = selection_all_cards;
    Json selection_records = Json::array();
    for (const auto& pick : game.selection_picks()) {
        selection_records.push_back({
            {"player", pick.player},
            {"card_index", pick.card_index},
            {"position", pick.position},
        });
    }
    view["selection_records"] = selection_records;
    view["selection_current"] = game.current_player();
    view["selection_remaining"] = game.selection_remaining();
    view["selection_order"] = game.selection_order_at_start();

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

    Json players = Json::array();
    for (int player = 0; player < game.options().player_count; ++player) {
        const auto& state = game.players()[static_cast<std::size_t>(player)];
        Json board = Json::array();
        for (int position = 1; position <= 19; ++position) {
            board.push_back(optional_card_json(state.board.cells()[static_cast<std::size_t>(position)]));
        }
        const bool valuable_one = has_valuable_one(event);
        const BoardBreakdown breakdown = state.board.breakdown(valuable_one);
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
        players.push_back({
            {"id", player},
            {"number", player + 1},
            {"hp", state.hp},
            {"alive", state.out_round == 0},
            {"out_round", state.out_round},
            {"never_lost", state.never_lost},
            {"base_score", breakdown.base_score},
            {"valuable_one_bonus", breakdown.valuable_one_bonus},
            {"total_score", breakdown.total_score},
            {"rank_score", game.rank_score(player)},
            {"game_score", game.game_score(player)},
            {"filled_count", state.board.filled_count()},
            {"board", board},
            {"line_count", breakdown.line_count},
            {"completed_lines", completed_lines},
            {"line_details", line_details},
            {"line_counts", line_counts},
        });
    }
    view["players"] = players;
    return view;
}

Json make_game_response(const Game& game, int* steps = nullptr) {
    Json response;
    response["ok"] = true;
    response["state"] = game.serialize_state();
    response["view"] = view_json(game);
    response["log"] = game.log();
    if (steps != nullptr) {
        response["steps"] = *steps;
    }
    return response;
}

Json action_json(const Action& action) {
    return Json{
        {"player", action.player},
        {"card", action.card},
        {"position", action.position},
    };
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

Json handle_new_game(const Json& request) {
    const GameOptions options = parse_game_options(request);
    Game game(options);
    return make_game_response(game);
}

Json handle_step(const Json& request) {
    Game game = game_from_request(request);
    const auto actions = parse_actions(request);
    const StepOutcome outcome = game.apply(actions);
    if (!outcome.ok) {
        return error_response(outcome.error);
    }
    return make_game_response(game);
}

Json handle_auto_step(const Json& request) {
    Game game = game_from_request(request);
    const auto bots = parse_bots(request, game.options().player_count);
    const StepOutcome outcome = auto_step(game, bots);
    if (!outcome.ok) {
        return error_response(outcome.error);
    }
    return make_game_response(game);
}

Json handle_auto_to_end(const Json& request) {
    Game game = game_from_request(request);
    const auto bots = parse_bots(request, game.options().player_count);
    const int max_steps = request.value("max_steps", 5000);
    int steps = 0;
    const StepOutcome outcome = auto_to_end(game, bots, max_steps, &steps);
    if (!outcome.ok) {
        return error_response(outcome.error);
    }
    return make_game_response(game, &steps);
}

Json handle_simulate(const Json& request) {
    const GameOptions options = parse_game_options(request);
    const int repeat = std::max(1, request.value("repeat", 1));
    const int max_steps = request.value("max_steps", 5000);
    const auto bots = parse_bots(request, options.player_count);

    const auto started = std::chrono::steady_clock::now();
    Game last_game(options);
    int steps = 0;
    for (int game_index = 0; game_index < repeat; ++game_index) {
        last_game = Game(options);
        const StepOutcome outcome = auto_to_end(last_game, bots, max_steps, &steps);
        if (!outcome.ok) {
            return error_response(outcome.error);
        }
    }
    const auto elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
    Json response = make_game_response(last_game, &steps);
    response["games"] = repeat;
    response["elapsed_ms"] = elapsed;
    response["average_ms"] = elapsed / repeat;
    return response;
}

Json analyze_player(const Game& game, int player, int limit) {
    const auto candidates = enumerate_moves(game, player);

    Json result;
    result["ok"] = true;
    result["phase"] = phase_key(game.phase());
    result["phase_name"] = phase_display_name(game.phase());
    result["round"] = game.round();
    result["player"] = player;
    result["limit"] = limit;
    result["note"] = "M0 启发式分析：只看当前一步的即时得分与连线潜力，尚未接入学习模型。";

    if (game.phase() == Phase::Selection) {
        Json cards = Json::array();
        for (const auto& card : game.selection_cards()) {
            cards.push_back(card_json(card));
        }
        result["cards"] = cards;
    } else {
        const Card* card = game.card_for(player);
        result["card"] = card != nullptr ? card_json(*card) : Json(nullptr);
    }

    Json list = Json::array();
    const int returned = std::min(static_cast<int>(candidates.size()), limit);
    for (int i = 0; i < returned; ++i) {
        const auto& candidate = candidates[static_cast<std::size_t>(i)];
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
            {"recommended", i == 0},
        };
        Json directions = Json::object();
        for (int direction_index = 0; direction_index < 3; ++direction_index) {
            directions[direction_key(
                static_cast<Direction>(direction_index))] =
                direction_candidate_json(
                    candidate.directions[static_cast<std::size_t>(direction_index)]);
        }
        item["directions"] = directions;
        if (game.phase() == Phase::Selection && candidate.card_id > 0) {
            item["card"] = card_json(
                game.selection_cards()[static_cast<std::size_t>(candidate.card_id - 1)]);
        }
        list.push_back(std::move(item));
    }
    result["candidates"] = list;
    return result;
}

Json handle_analyze(const Json& request) {
    Game game = game_from_request(request);
    if (game.is_over()) {
        return error_response("对局已经结束，无法分析");
    }
    const int player = request.value("player", 0);
    const int limit = std::max(1, request.value("limit", 12));
    return analyze_player(game, player, limit);
}

Json handle_analyze_all(const Json& request) {
    Game game = game_from_request(request);
    if (game.is_over()) {
        return error_response("对局已经结束，无法分析");
    }
    std::vector<int> actors;
    if (game.phase() == Phase::Selection) {
        actors.push_back(game.current_player());
    } else {
        for (int player = 0; player < game.options().player_count; ++player) {
            if (game.is_alive(player)) {
                actors.push_back(player);
            }
        }
    }
    Json results = Json::array();
    for (const int player : actors) {
        results.push_back(analyze_player(game, player, 180));
    }
    return Json{
        {"ok", true},
        {"phase", phase_key(game.phase())},
        {"round", game.round()},
        {"results", results},
    };
}

Json handle_bot_action(const Json& request) {
    Game game = game_from_request(request);
    if (game.is_over()) {
        return error_response("对局已经结束，无法选择行动");
    }
    if (!request.contains("player") || !request.at("player").is_number_integer()) {
        return error_response("需要 player");
    }
    const int player = request.at("player").get<int>();
    if (player < 0 || player >= game.options().player_count) {
        return error_response("玩家编号无效");
    }
    if (!game.is_alive(player)) {
        return error_response("该玩家已经被淘汰");
    }
    if (game.phase() == Phase::Selection && player != game.current_player()) {
        return error_response("当前不是该玩家的选牌回合");
    }
    if (!request.contains("bot") || !request.at("bot").is_string()) {
        return error_response("需要 bot");
    }
    std::vector<std::string> bots(static_cast<std::size_t>(game.options().player_count),
                                  "timeout");
    bots[static_cast<std::size_t>(player)] =
        normalize_bot_name(request.at("bot").get<std::string>());
    const auto actions = choose_bot_actions(game, bots, game.bot_counter());
    for (const auto& action : actions) {
        if (action.player == player) {
            return Json{{"ok", true}, {"action", action_json(action)}};
        }
    }
    return error_response("当前阶段该玩家没有行动");
}

Json handle_bot_actions(const Json& request) {
    Game game = game_from_request(request);
    if (game.is_over()) {
        return error_response("对局已经结束，无法选择行动");
    }
    const auto bots = parse_bots(request, game.options().player_count);
    const auto actions = choose_bot_actions(game, bots, game.bot_counter());
    Json result = Json::array();
    for (const auto& action : actions) {
        result.push_back(action_json(action));
    }
    return Json{{"ok", true}, {"actions", result}};
}

Json handle_view_state(const Json& request) {
    Game game = game_from_request(request);
    return make_game_response(game);
}

Json handle_score_board(const Json& request) {
    if (!request.contains("board") || !request.at("board").is_array() ||
        request.at("board").size() != 19) {
        return error_response("board 必须是长度为 19 的数组");
    }
    int event_option = 1; // default to no event; sandbox scoring has no random roll
    if (request.contains("event")) {
        event_option = parse_event_option(request.at("event"));
    }
    const int resolved_option = event_option == 0 ? 1 : event_option;
    const SpecialEvent event = event_from_option(resolved_option);

    Board board;
    const auto& board_json = request.at("board");
    for (int position = 1; position <= 19; ++position) {
        const auto card = optional_card_from_json(board_json.at(static_cast<std::size_t>(position - 1)));
        if (card.has_value()) {
            board.fill(position, *card);
        }
    }
    const BoardBreakdown breakdown = board.breakdown(has_valuable_one(event));

    Json lines = Json::array();
    for (const auto& line : breakdown.lines) {
        lines.push_back({
            {"index", line.index},
            {"direction", direction_key(line.direction)},
            {"symbol", direction_symbol(line.direction)},
            {"positions", line.positions},
            {"filled", line.filled},
            {"compatible", line.compatible},
            {"complete", line.complete},
            {"matched_value", line.matched_value},
            {"score", line.score},
            {"complete_one", line.complete_one},
        });
    }
    return Json{
        {"ok", true},
        {"event", event_key(event)},
        {"event_name", event_display_name(event)},
        {"base_score", breakdown.base_score},
        {"valuable_one_bonus", breakdown.valuable_one_bonus},
        {"total_score", breakdown.total_score},
        {"line_count", breakdown.line_count},
        {"filled_count", board.filled_count()},
        {"lines", lines},
    };
}

} // namespace

std::string handle_command(const std::string& command, const std::string& request_json) {
    try {
        Json request = Json::object();
        if (!request_json.empty()) {
            request = Json::parse(request_json);
        }
        Json response;
        if (command == "new_game") {
            response = handle_new_game(request);
        } else if (command == "step") {
            response = handle_step(request);
        } else if (command == "auto_step") {
            response = handle_auto_step(request);
        } else if (command == "auto_to_end") {
            response = handle_auto_to_end(request);
        } else if (command == "simulate") {
            response = handle_simulate(request);
        } else if (command == "analyze") {
            response = handle_analyze(request);
        } else if (command == "analyze_all") {
            response = handle_analyze_all(request);
        } else if (command == "score_board") {
            response = handle_score_board(request);
        } else if (command == "bot_action") {
            response = handle_bot_action(request);
        } else if (command == "bot_actions") {
            response = handle_bot_actions(request);
        } else if (command == "view_state") {
            response = handle_view_state(request);
        } else if (command.rfind("visible_", 0) == 0) {
            response = handle_visible_command(command, request);
        } else {
            response = error_response("未知命令: " + command);
        }
        return response.dump();
    } catch (const std::exception& error) {
        return error_response(error.what()).dump();
    }
}

} // namespace cloudcomb
