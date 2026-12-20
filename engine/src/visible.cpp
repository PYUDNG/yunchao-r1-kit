#include "cloudcomb/visible.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <tuple>

#include <nlohmann/json.hpp>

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

Phase phase_from_key(const std::string& key) {
    if (key == "initial") return Phase::Initial;
    if (key == "normal") return Phase::Normal;
    if (key == "selection") return Phase::Selection;
    if (key == "game_over") return Phase::GameOver;
    throw std::invalid_argument("未知的阶段: " + key);
}

void consume_pool2(int count, int* remaining, int cycle_total) {
    const int cycle = std::max(cycle_total, 1);
    for (int index = 0; index < count; ++index) {
        if (*remaining <= 0) {
            *remaining = cycle;
        }
        --*remaining;
    }
}

Card selected_card_at(const std::vector<Card>& cards, int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= cards.size()) {
        throw std::invalid_argument("选牌编号无效");
    }
    return cards[static_cast<std::size_t>(index)];
}

} // namespace

VisibleGame::VisibleGame(const GameOptions& input) : options(input) {
    if (options.player_count < 2 || options.player_count > 8) {
        throw std::invalid_argument("玩家数量必须在 2~8 之间");
    }
    if (options.initial_hp < 50 || options.initial_hp > 1000) {
        throw std::invalid_argument("初始血量必须在 50~1000 之间");
    }
    if (options.event_option < 1 || options.event_option > 9) {
        throw std::invalid_argument("可见局面必须使用已确定的实际事件");
    }
    event = event_from_option(options.event_option);
    version = 1;
    round = 1;
    phase = Phase::Initial;
    players.assign(static_cast<std::size_t>(options.player_count), VisiblePlayerState{});
    for (auto& player : players) {
        player.hp = options.initial_hp;
        player.never_lost = true;
        player.out_round = 0;
    }
    fought_rounds = 0;
    damage_rate = initial_damage_rate(options.player_count);
    initial_cards.assign(static_cast<std::size_t>(options.player_count), std::nullopt);
    shared_card.reset();
    selection_cards.clear();
    selection_order.clear();
    selection_records.clear();
    pending_actions.clear();
    next_card.reset();
    awaiting_battle = false;
    pool1_remaining = pool1_total(event);
    pool2_remaining = pool2_total(event);
    pool2_cycle_total = pool2_total(event);
    assumptions.clear();

    if (has_windfall(event)) {
        for (auto& card : initial_cards) {
            card = Card();
        }
    } else {
        const int total = pool2_total(event);
        const int draw_count =
            std::min(std::max(3 * options.player_count, options.player_count + 6), total);
        pool2_cycle_total = total + (draw_count - options.player_count);
        pool2_remaining = total - options.player_count;
    }
}

std::string VisibleGame::serialize_state() const {
    Json json;
    json["version"] = version;
    json["options"] = {
        {"players", options.player_count},
        {"initial_hp", options.initial_hp},
        {"event_option", options.event_option},
        {"select_order", static_cast<int>(options.select_order)},
        {"score_mode", static_cast<int>(options.score_mode)},
    };
    json["event"] = event_key(event);
    json["round"] = round;
    json["phase"] = phase_key(phase);
    json["players"] = Json::array();
    for (const auto& player : players) {
        Json board = Json::array();
        for (int position = 1; position <= 19; ++position) {
            board.push_back(optional_card_json(player.board.card_at(position)
                                                  ? std::optional<Card>(*player.board.card_at(position))
                                                  : std::nullopt));
        }
        json["players"].push_back({
            {"board", board},
            {"hp", player.hp},
            {"never_lost", player.never_lost},
            {"out_round", player.out_round},
        });
    }
    json["fought_rounds"] = fought_rounds;
    json["damage_rate"] = damage_rate;
    json["shared_card"] = optional_card_json(shared_card);
    json["next_card"] = optional_card_json(next_card);
    json["initial_cards"] = Json::array();
    for (const auto& card : initial_cards) {
        json["initial_cards"].push_back(optional_card_json(card));
    }
    json["selection_cards"] = Json::array();
    for (const auto& card : selection_cards) {
        json["selection_cards"].push_back(card_json(card));
    }
    json["selection_order"] = selection_order;
    json["selection_records"] = Json::array();
    for (const auto& record : selection_records) {
        json["selection_records"].push_back({
            {"player", record.player},
            {"card_index", record.card_index},
            {"position", record.position},
        });
    }
    json["pending_actions"] = Json::array();
    for (const auto& action : pending_actions) {
        json["pending_actions"].push_back({
            {"player", action.player},
            {"position", action.position},
            {"card", optional_card_json(action.card)},
        });
    }
    json["pool1_remaining"] = pool1_remaining;
    json["pool2_remaining"] = pool2_remaining;
    json["pool2_cycle_total"] = pool2_cycle_total;
    json["awaiting_battle"] = awaiting_battle;
    json["assumptions"] = assumptions;
    return json.dump();
}

VisibleGame VisibleGame::deserialize_state(const std::string& text) {
    Json json = Json::parse(text);
    VisibleGame game;
    game.version = json.value("version", 1);
    if (game.version != 1) {
        throw std::invalid_argument("不支持的可见局面版本");
    }
    const auto& options = json.at("options");
    game.options.player_count = options.at("players").get<int>();
    game.options.initial_hp = options.at("initial_hp").get<int>();
    game.options.event_option = options.at("event_option").get<int>();
    if (options.contains("select_order")) {
        game.options.select_order = parse_select_order(options.at("select_order"));
    }
    if (options.contains("score_mode")) {
        game.options.score_mode = parse_score_mode(options.at("score_mode"));
    }
    if (game.options.player_count < 2 || game.options.player_count > 8 ||
        game.options.event_option < 1 || game.options.event_option > 9) {
        throw std::invalid_argument("可见局面的基础信息无效");
    }
    game.event = event_from_option(game.options.event_option);
    if (json.contains("event") &&
        json.at("event").get<std::string>() != event_key(game.event)) {
        throw std::invalid_argument("可见局面的事件信息不一致");
    }
    game.round = json.at("round").get<int>();
    game.phase = phase_from_key(json.at("phase").get<std::string>());
    game.players.assign(static_cast<std::size_t>(game.options.player_count),
                        VisiblePlayerState{});
    const auto& players = json.at("players");
    if (static_cast<int>(players.size()) != game.options.player_count) {
        throw std::invalid_argument("可见局面的玩家数量不一致");
    }
    for (int player = 0; player < game.options.player_count; ++player) {
        const auto& item = players.at(static_cast<std::size_t>(player));
        const auto& board = item.at("board");
        if (board.size() != 19) {
            throw std::invalid_argument("可见局面的棋盘长度必须为 19");
        }
        for (int position = 1; position <= 19; ++position) {
            const auto card = optional_card_from_json(
                board.at(static_cast<std::size_t>(position - 1)));
            if (card.has_value()) {
                game.players[static_cast<std::size_t>(player)].board.fill(position, *card);
            }
        }
        game.players[static_cast<std::size_t>(player)].hp = item.at("hp").get<int>();
        game.players[static_cast<std::size_t>(player)].never_lost =
            item.value("never_lost", true);
        game.players[static_cast<std::size_t>(player)].out_round =
            item.value("out_round", 0);
    }
    game.fought_rounds = json.at("fought_rounds").get<int>();
    game.damage_rate = json.at("damage_rate").get<double>();
    game.shared_card = optional_card_from_json(json.at("shared_card"));
    game.next_card = optional_card_from_json(json.at("next_card"));
    game.initial_cards.clear();
    for (const auto& item : json.at("initial_cards")) {
        game.initial_cards.push_back(optional_card_from_json(item));
    }
    while (static_cast<int>(game.initial_cards.size()) < game.options.player_count) {
        game.initial_cards.push_back(std::nullopt);
    }
    game.initial_cards.resize(static_cast<std::size_t>(game.options.player_count));
    game.selection_cards.clear();
    for (const auto& item : json.at("selection_cards")) {
        game.selection_cards.push_back(card_from_json(item));
    }
    game.selection_order = json.at("selection_order").get<std::vector<int>>();
    game.selection_records.clear();
    for (const auto& item : json.at("selection_records")) {
        game.selection_records.push_back(VisibleSelectionRecord{
            item.at("player").get<int>(),
            item.at("card_index").get<int>(),
            item.at("position").get<int>(),
        });
    }
    game.pending_actions.clear();
    for (const auto& item : json.at("pending_actions")) {
        game.pending_actions.push_back(VisiblePendingAction{
            item.at("player").get<int>(),
            item.at("position").get<int>(),
            optional_card_from_json(item.at("card")),
        });
    }
    game.pool1_remaining = json.at("pool1_remaining").get<int>();
    game.pool2_remaining = json.at("pool2_remaining").get<int>();
    game.pool2_cycle_total = json.at("pool2_cycle_total").get<int>();
    game.awaiting_battle = json.value("awaiting_battle", false);
    game.assumptions = json.value("assumptions", std::vector<std::string>{});
    return game;
}

int VisibleGame::alive_count() const {
    int count = 0;
    for (const auto& player : players) {
        if (player.out_round == 0) {
            ++count;
        }
    }
    return count;
}

bool VisibleGame::is_alive(int player) const {
    return player >= 0 && player < options.player_count &&
           players[static_cast<std::size_t>(player)].out_round == 0;
}

std::optional<Card> VisibleGame::card_for(int player) const {
    if (player < 0 || player >= options.player_count) {
        return std::nullopt;
    }
    if (phase == Phase::Initial) {
        return initial_cards[static_cast<std::size_t>(player)];
    }
    if (phase == Phase::Normal) {
        return shared_card;
    }
    return std::nullopt;
}

std::vector<int> VisibleGame::selection_prefix_players() const {
    std::vector<int> result;
    for (const int player : selection_order) {
        const auto found = std::find_if(
            selection_records.begin(), selection_records.end(),
            [player](const VisibleSelectionRecord& record) {
                return record.player == player;
            });
        if (found == selection_records.end()) {
            break;
        }
        result.push_back(player);
    }
    return result;
}

std::vector<int> VisibleGame::selection_remaining_players() const {
    const auto prefix = selection_prefix_players();
    if (prefix.size() >= selection_order.size()) {
        return {};
    }
    return std::vector<int>(selection_order.begin() +
                                static_cast<std::ptrdiff_t>(prefix.size()),
                            selection_order.end());
}

int VisibleGame::selection_current_player() const {
    const auto remaining = selection_remaining_players();
    return remaining.empty() ? -1 : remaining.front();
}

std::vector<int> VisibleGame::selection_remaining_indices() const {
    const auto prefix = selection_prefix_players();
    std::set<int> chosen;
    for (const int player : prefix) {
        const auto found = std::find_if(
            selection_records.begin(), selection_records.end(),
            [player](const VisibleSelectionRecord& record) {
                return record.player == player;
            });
        if (found != selection_records.end()) {
            chosen.insert(found->card_index);
        }
    }
    std::vector<int> result;
    for (int index = 0; index < static_cast<int>(selection_cards.size()); ++index) {
        if (chosen.count(index) == 0) {
            result.push_back(index);
        }
    }
    return result;
}

std::vector<Card> VisibleGame::selection_remaining_cards() const {
    std::vector<Card> result;
    for (const int index : selection_remaining_indices()) {
        result.push_back(selection_cards[static_cast<std::size_t>(index)]);
    }
    return result;
}

std::vector<int> VisibleGame::selection_available_indices() const {
    std::set<int> used;
    for (const auto& record : selection_records) {
        used.insert(record.card_index);
    }
    std::vector<int> result;
    for (int index = 0; index < static_cast<int>(selection_cards.size()); ++index) {
        if (used.count(index) == 0) {
            result.push_back(index);
        }
    }
    return result;
}

void VisibleGame::set_shared_card(const Card& card) {
    if (phase != Phase::Normal || awaiting_battle) {
        throw std::invalid_argument("当前不在普通回合，不能录入公共牌");
    }
    if (!pending_actions.empty()) {
        throw std::invalid_argument("已经记录了本回合行动，请先撤销后再修改公共牌");
    }
    if (!card_is_valid(card)) {
        throw std::invalid_argument("卡牌数字不属于对应的三个方向");
    }
    shared_card = card;
}

void VisibleGame::set_initial_card(int player, const Card& card) {
    if (phase != Phase::Initial || awaiting_battle) {
        throw std::invalid_argument("当前不在初始回合，不能录入初始牌");
    }
    if (!is_alive(player)) {
        throw std::invalid_argument("玩家编号无效或已淘汰");
    }
    if (std::any_of(pending_actions.begin(), pending_actions.end(),
                    [player](const VisiblePendingAction& action) {
                        return action.player == player;
                    })) {
        throw std::invalid_argument("该玩家已经记录本回合行动，请先撤销后再修改初始牌");
    }
    if (!card_is_valid(card)) {
        throw std::invalid_argument("卡牌数字不属于对应的三个方向");
    }
    initial_cards[static_cast<std::size_t>(player)] = card;
}

void VisibleGame::set_next_card(const std::optional<Card>& card) {
    if (phase != Phase::Normal) {
        throw std::invalid_argument("下一张牌提示只会在普通回合出现");
    }
    if (card.has_value() && !has_foresee(event)) {
        throw std::invalid_argument("当前事件不会公布下一张牌");
    }
    if (card.has_value() && !card_is_valid(*card)) {
        throw std::invalid_argument("卡牌数字不属于对应的三个方向");
    }
    next_card = card;
}

void VisibleGame::set_selection_cards(const std::vector<Card>& cards) {
    if (phase != Phase::Selection) {
        throw std::invalid_argument("当前不在选秀回合");
    }
    if (!selection_records.empty()) {
        throw std::invalid_argument("选牌记录已经存在，请先撤销记录后再修改可选牌");
    }
    for (const auto& card : cards) {
        if (!card_is_valid(card)) {
            throw std::invalid_argument("卡牌数字不属于对应的三个方向");
        }
    }
    const int expected = selection_order.empty()
                             ? alive_count() + 1
                             : static_cast<int>(selection_order.size()) + 1;
    if (static_cast<int>(cards.size()) > expected) {
        throw std::invalid_argument("选秀可选牌不能超过待选玩家数加 1");
    }
    selection_cards = cards;
}

void VisibleGame::set_selection_order(const std::vector<int>& order) {
    if (phase != Phase::Selection) {
        throw std::invalid_argument("当前不在选秀回合");
    }
    if (!selection_records.empty()) {
        throw std::invalid_argument("选牌记录已经存在，请先撤销记录后再修改选秀顺序");
    }
    std::set<int> seen;
    for (const int player : order) {
        if (!is_alive(player)) {
            throw std::invalid_argument("选秀顺序中包含无效或已淘汰的玩家");
        }
        if (!seen.insert(player).second) {
            throw std::invalid_argument("选秀顺序中不能重复出现同一名玩家");
        }
    }
    if (!selection_cards.empty() &&
        static_cast<int>(selection_cards.size()) > static_cast<int>(order.size()) + 1) {
        throw std::invalid_argument("选秀可选牌不能超过待选玩家数加 1");
    }
    selection_order = order;
}

void VisibleGame::record_action(int player, int position, const std::optional<Card>& card,
                                std::optional<int> card_index) {
    if (phase == Phase::GameOver) {
        throw std::invalid_argument("对局已经结束");
    }
    if (awaiting_battle) {
        throw std::invalid_argument("本轮行动已全部记录，请先完成对战结算");
    }
    if (!is_alive(player)) {
        throw std::invalid_argument("玩家编号无效或已淘汰");
    }
    if (position < 0 || position > 19) {
        throw std::invalid_argument("放置位置必须在 0~19 之间");
    }

    if (phase == Phase::Selection) {
        if (selection_order.empty()) {
            throw std::invalid_argument("请先录入选秀顺序");
        }
        if (selection_cards.empty()) {
            throw std::invalid_argument("请先录入选秀可选牌");
        }
        if (static_cast<int>(selection_cards.size()) !=
            static_cast<int>(selection_order.size()) + 1) {
            throw std::invalid_argument("请先录完选秀可选牌");
        }
        if (std::find(selection_order.begin(), selection_order.end(), player) ==
            selection_order.end()) {
            throw std::invalid_argument("该玩家不在本回合选秀顺序中");
        }
        if (std::any_of(selection_records.begin(), selection_records.end(),
                        [player](const VisibleSelectionRecord& record) {
                            return record.player == player;
                        })) {
            throw std::invalid_argument("该玩家本回合已经选牌");
        }
        if (!card_index.has_value()) {
            throw std::invalid_argument("选秀行动需要指定卡牌编号");
        }
        const int index = *card_index;
        if (index < 0 || index >= static_cast<int>(selection_cards.size())) {
            throw std::invalid_argument("选牌编号无效");
        }
        if (std::any_of(selection_records.begin(), selection_records.end(),
                        [index](const VisibleSelectionRecord& record) {
                            return record.card_index == index;
                        })) {
            throw std::invalid_argument("这张选秀牌已经被其他玩家记录");
        }
        selection_records.push_back(VisibleSelectionRecord{player, index, position});
        if (static_cast<int>(selection_records.size()) ==
            static_cast<int>(selection_order.size())) {
            apply_selection_records_to_players(selection_records);
            advance_round();
        }
        return;
    }

    if (phase != Phase::Initial && phase != Phase::Normal) {
        throw std::invalid_argument("当前阶段不能记录行动");
    }
    if (std::any_of(pending_actions.begin(), pending_actions.end(),
                    [player](const VisiblePendingAction& action) {
                        return action.player == player;
                    })) {
        throw std::invalid_argument("该玩家本回合已经记录行动");
    }

    std::optional<Card> played;
    if (phase == Phase::Normal) {
        if (!shared_card.has_value()) {
            throw std::invalid_argument("请先录入本轮公共牌");
        }
        played = shared_card;
    } else if (position != 0) {
        const auto& known = initial_cards[static_cast<std::size_t>(player)];
        if (known.has_value()) {
            if (card.has_value() && *card != *known) {
                throw std::invalid_argument("放置的牌与已经录入的初始牌不一致");
            }
            played = known;
        } else if (card.has_value()) {
            if (!card_is_valid(*card)) {
                throw std::invalid_argument("卡牌数字不属于对应的三个方向");
            }
            played = card;
        } else {
            throw std::invalid_argument("请先录入该玩家放置的初始牌");
        }
    } else if (card.has_value() && !card_is_valid(*card)) {
        throw std::invalid_argument("卡牌数字不属于对应的三个方向");
    }

    pending_actions.push_back(VisiblePendingAction{player, position, played});
    if (static_cast<int>(pending_actions.size()) == alive_count()) {
        apply_pending_actions();
    }
}

void VisibleGame::apply_pending_actions() {
    for (const auto& action : pending_actions) {
        auto& player = players[static_cast<std::size_t>(action.player)];
        if (action.position == 0) {
            continue;
        }
        if (!action.card.has_value()) {
            throw std::logic_error("记录行动时缺少放置牌");
        }
        player.board.fill(action.position, *action.card);
    }
    pending_actions.clear();
    if (phase == Phase::Normal && round >= 3) {
        awaiting_battle = true;
        return;
    }
    advance_round();
}

void VisibleGame::apply_selection_records_to_players(
    const std::vector<VisibleSelectionRecord>& records) {
    for (const auto& record : records) {
        if (record.position == 0) {
            continue;
        }
        auto& player = players[static_cast<std::size_t>(record.player)];
        player.board.fill(record.position, selected_card_at(selection_cards, record.card_index));
    }
}

void VisibleGame::advance_round() {
    const std::optional<Card> carried_next =
        has_foresee(event) ? next_card : std::nullopt;
    pending_actions.clear();
    awaiting_battle = false;
    initial_cards.assign(static_cast<std::size_t>(options.player_count), std::nullopt);
    shared_card.reset();
    selection_cards.clear();
    selection_order.clear();
    selection_records.clear();
    next_card.reset();

    ++round;
    if (round > 1 && !Game::is_selection_round(round) && pool1_remaining <= 0) {
        phase = Phase::GameOver;
        return;
    }
    if (Game::is_selection_round(round)) {
        phase = Phase::Selection;
        if (options.select_order == SelectOrder::Sequential) {
            std::vector<int> order;
            for (int player = 0; player < options.player_count; ++player) {
                if (is_alive(player)) {
                    order.push_back(player);
                }
            }
            std::sort(order.begin(), order.end(), [this](int left, int right) {
                const auto& a = players[static_cast<std::size_t>(left)];
                const auto& b = players[static_cast<std::size_t>(right)];
                const int64_t a_score = a.board.total_score(has_valuable_one(event));
                const int64_t b_score = b.board.total_score(has_valuable_one(event));
                return std::make_tuple(a.hp, a_score, left) <
                       std::make_tuple(b.hp, b_score, right);
            });
            selection_order = std::move(order);
        }
        consume_pool2(alive_count() + 1, &pool2_remaining, pool2_cycle_total);
        return;
    }
    if (round == 1) {
        phase = Phase::Initial;
        return;
    }
    phase = Phase::Normal;
    if (pool1_remaining > 0) {
        --pool1_remaining;
    }
    if (has_foresee(event) && carried_next.has_value()) {
        shared_card = carried_next;
    }
}

VisibleBattlePreview VisibleGame::preview_battle(
    const std::vector<VisiblePairing>& pairings) const {
    VisibleBattlePreview result;
    const int count = options.player_count;
    std::vector<int64_t> scores(static_cast<std::size_t>(count), 0);
    for (int player = 0; player < count; ++player) {
        scores[static_cast<std::size_t>(player)] =
            players[static_cast<std::size_t>(player)].board.total_score(
                has_valuable_one(event));
    }
    result.hp_after.assign(static_cast<std::size_t>(count), 0);
    result.damage_by_player.assign(static_cast<std::size_t>(count), 0);
    for (int player = 0; player < count; ++player) {
        result.hp_after[static_cast<std::size_t>(player)] =
            players[static_cast<std::size_t>(player)].hp;
    }
    const int alive = alive_count();
    if (alive <= 1) {
        result.errors.push_back("当前没有可进行的玩家对战");
        result.valid = false;
        return result;
    }
    if (pairings.empty()) {
        result.errors.push_back("请录入本轮配对");
        result.valid = false;
        return result;
    }
    std::vector<int> real_count(static_cast<std::size_t>(count), 0);
    int mirror_matches = 0;
    for (std::size_t index = 0; index < pairings.size(); ++index) {
        const auto& pairing = pairings[index];
        if (!is_alive(pairing.a) || !is_alive(pairing.b)) {
            result.errors.push_back("配对中包含无效或已淘汰的玩家");
            continue;
        }
        if (pairing.a == pairing.b) {
            result.errors.push_back("同一名玩家不能和自己配对");
            continue;
        }
        if (pairing.mirror < 0 || pairing.mirror > 2) {
            result.errors.push_back("镜像标记无效");
            continue;
        }
        if (pairing.mirror == 0) {
            ++real_count[static_cast<std::size_t>(pairing.a)];
            ++real_count[static_cast<std::size_t>(pairing.b)];
        } else if (pairing.mirror == 1) {
            ++real_count[static_cast<std::size_t>(pairing.b)];
            ++mirror_matches;
        } else {
            ++real_count[static_cast<std::size_t>(pairing.a)];
            ++mirror_matches;
        }
    }
    if (mirror_matches != alive % 2) {
        result.errors.push_back(alive % 2 == 0 ? "存活人数为偶数，本轮没有镜像战"
                                               : "存活人数为奇数，必须指定一场镜像战");
    }
    for (int player = 0; player < count; ++player) {
        if (!is_alive(player)) {
            continue;
        }
        if (real_count[static_cast<std::size_t>(player)] == 0) {
            result.errors.push_back("有存活玩家没有作为真实参战者出现");
            break;
        }
        if (real_count[static_cast<std::size_t>(player)] > 1) {
            result.errors.push_back("有存活玩家作为真实参战者出现了多次");
            break;
        }
    }
    if (!result.errors.empty()) {
        result.valid = false;
        return result;
    }
    for (const auto& pairing : pairings) {
        VisibleMatchPreview match;
        match.a = pairing.a;
        match.b = pairing.b;
        match.mirror = pairing.mirror;
        match.score_a = scores[static_cast<std::size_t>(pairing.a)];
        match.score_b = scores[static_cast<std::size_t>(pairing.b)];
        if (pairing.mirror == 0) {
            if (match.score_a != match.score_b) {
                match.loser = match.score_a < match.score_b ? pairing.a : pairing.b;
                match.damage = static_cast<int>(
                    std::abs(static_cast<double>(match.score_a - match.score_b)) *
                    damage_rate);
                result.damage_by_player[static_cast<std::size_t>(match.loser)] +=
                    match.damage;
            }
        } else {
            const int real_player = pairing.mirror == 1 ? pairing.b : pairing.a;
            const int mirror_body = pairing.mirror == 1 ? pairing.a : pairing.b;
            const int64_t real_score = scores[static_cast<std::size_t>(real_player)];
            const int64_t mirror_score = scores[static_cast<std::size_t>(mirror_body)];
            if (real_score < mirror_score) {
                match.loser = real_player;
                match.damage = static_cast<int>(
                    std::abs(static_cast<double>(real_score - mirror_score)) *
                    damage_rate);
                result.damage_by_player[static_cast<std::size_t>(real_player)] +=
                    match.damage;
            }
        }
        result.matches.push_back(match);
    }
    for (int player = 0; player < count; ++player) {
        result.hp_after[static_cast<std::size_t>(player)] -=
            result.damage_by_player[static_cast<std::size_t>(player)];
    }
    result.valid = true;
    return result;
}

void VisibleGame::settle_battle_hp(const std::map<int, int>& new_hp) {
    if (!awaiting_battle) {
        throw std::invalid_argument("当前不在等待对战结算");
    }
    for (const auto& [player, hp] : new_hp) {
        if (!is_alive(player)) {
            throw std::invalid_argument("不能修改已淘汰玩家的血量");
        }
        auto& state = players[static_cast<std::size_t>(player)];
        if (hp > state.hp) {
            throw std::invalid_argument("血量不会在单回合结算中增加");
        }
        if (hp < state.hp) {
            state.never_lost = false;
        }
        state.hp = hp;
    }
    settle_battle_after_damage();
}

void VisibleGame::settle_battle_pairings(const std::vector<VisiblePairing>& pairings) {
    if (!awaiting_battle) {
        throw std::invalid_argument("当前不在等待对战结算");
    }
    const auto preview = preview_battle(pairings);
    if (!preview.valid) {
        throw std::invalid_argument(preview.errors.empty() ? "配对无效" : preview.errors.front());
    }
    for (const auto& match : preview.matches) {
        if (match.loser < 0) {
            continue;
        }
        auto& player = players[static_cast<std::size_t>(match.loser)];
        player.never_lost = false;
        player.hp -= match.damage;
    }
    settle_battle_after_damage();
}

void VisibleGame::settle_battle_after_damage() {
    awaiting_battle = false;
    ++fought_rounds;
    damage_rate = damage_rate_for(options.player_count, fought_rounds);
    for (auto& player : players) {
        if (player.out_round == 0 && player.hp <= 0) {
            player.out_round = round;
        }
    }
    if (alive_count() <= 1) {
        phase = Phase::GameOver;
        pending_actions.clear();
        return;
    }
    advance_round();
}

std::vector<std::string> VisibleGame::analyze_missing(int player) const {
    std::vector<std::string> missing;
    if (player < 0 || player >= options.player_count) {
        missing.push_back("玩家编号无效");
        return missing;
    }
    if (phase == Phase::GameOver) {
        missing.push_back("对局已经结束");
        return missing;
    }
    if (awaiting_battle) {
        missing.push_back("本轮行动已全部记录，请先完成对战结算");
        return missing;
    }
    if (!is_alive(player)) {
        missing.push_back("该玩家已经被淘汰");
        return missing;
    }
    if (phase == Phase::Selection) {
        if (selection_order.empty()) {
            missing.push_back("选秀顺序");
            return missing;
        }
        if (selection_cards.empty()) {
            missing.push_back("选秀可选牌");
            return missing;
        }
        if (static_cast<int>(selection_cards.size()) !=
            static_cast<int>(selection_order.size()) + 1) {
            const int remaining =
                static_cast<int>(selection_order.size()) + 1 -
                static_cast<int>(selection_cards.size());
            missing.push_back("选秀可选牌还差 " + std::to_string(remaining) + " 张");
            return missing;
        }
        if (std::find(selection_order.begin(), selection_order.end(), player) ==
            selection_order.end()) {
            missing.push_back("该玩家不在本回合选秀顺序中");
            return missing;
        }
        if (std::any_of(selection_records.begin(), selection_records.end(),
                        [player](const VisibleSelectionRecord& record) {
                            return record.player == player;
                        })) {
            missing.push_back("该玩家本回合已经选牌");
            return missing;
        }
        if (player != selection_current_player()) {
            const auto remaining = selection_remaining_players();
            int before = 0;
            for (const int chooser : remaining) {
                if (chooser == player) {
                    break;
                }
                ++before;
            }
            missing.push_back("前面还有 " + std::to_string(before) +
                              " 名玩家的选牌未记录");
            return missing;
        }
        return missing;
    }
    if (std::any_of(pending_actions.begin(), pending_actions.end(),
                    [player](const VisiblePendingAction& action) {
                        return action.player == player;
                    })) {
        missing.push_back("该玩家本回合已经记录行动");
        return missing;
    }
    if (phase == Phase::Normal && !shared_card.has_value()) {
        missing.push_back("本轮公共牌");
    } else if (phase == Phase::Initial &&
               !initial_cards[static_cast<std::size_t>(player)].has_value()) {
        missing.push_back("你的初始牌");
    }
    return missing;
}

bool VisibleGame::analyze_ready(int player) const {
    return analyze_missing(player).empty();
}

std::vector<MoveCandidate> VisibleGame::analyze(int player) const {
    const auto missing = analyze_missing(player);
    if (!missing.empty()) {
        throw std::invalid_argument(missing.front());
    }
    std::vector<MoveCandidate> candidates;
    if (phase == Phase::Selection) {
        VisibleGame effective = *this;
        const auto prefix = selection_prefix_players();
        std::vector<VisibleSelectionRecord> records;
        for (const int prefix_player : prefix) {
            const auto found = std::find_if(
                effective.selection_records.begin(), effective.selection_records.end(),
                [prefix_player](const VisibleSelectionRecord& record) {
                    return record.player == prefix_player;
                });
            if (found != effective.selection_records.end()) {
                records.push_back(*found);
            }
        }
        effective.apply_selection_records_to_players(records);
        const auto remaining_indices = selection_remaining_indices();
        for (std::size_t index = 0; index < remaining_indices.size(); ++index) {
            const Card card = selection_cards[static_cast<std::size_t>(
                remaining_indices[index])];
            for (int position = 0; position <= 19; ++position) {
                candidates.push_back(evaluate_board_candidate(
                    effective.players[static_cast<std::size_t>(player)].board, event,
                    static_cast<int>(index) + 1, card, position));
            }
        }
        return candidates;
    }
    const auto card = card_for(player);
    if (!card.has_value()) {
        throw std::logic_error("分析时缺少当前牌");
    }
    for (int position = 0; position <= 19; ++position) {
        candidates.push_back(evaluate_board_candidate(
            players[static_cast<std::size_t>(player)].board, event, 0, *card, position));
    }
    return candidates;
}

} // namespace cloudcomb
