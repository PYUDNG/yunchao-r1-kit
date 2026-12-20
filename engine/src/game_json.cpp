#include "cloudcomb/game.hpp"

#include <nlohmann/json.hpp>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace cloudcomb {
namespace {

using nlohmann::json;

json card_to_json(const Card& card) {
    return json::array({card.points[0], card.points[1], card.points[2]});
}

json optional_card_to_json(const std::optional<Card>& card) {
    return card.has_value() ? card_to_json(*card) : json(nullptr);
}

Card card_from_json(const json& value) {
    if (!value.is_array() || value.size() != 3) {
        throw std::invalid_argument("卡牌数据必须是长度为 3 的数组");
    }
    return Card(value.at(0).get<int>(), value.at(1).get<int>(), value.at(2).get<int>());
}

std::optional<Card> optional_card_from_json(const json& value) {
    if (value.is_null()) {
        return std::nullopt;
    }
    return card_from_json(value);
}

Phase phase_from_key(const std::string& key) {
    if (key == "initial") return Phase::Initial;
    if (key == "normal") return Phase::Normal;
    if (key == "selection") return Phase::Selection;
    if (key == "game_over") return Phase::GameOver;
    throw std::invalid_argument("未知的对局阶段: " + key);
}

std::mt19937 rng_from_string(const std::string& text, const char* name) {
    std::istringstream input(text);
    std::mt19937 rng;
    input >> rng;
    if (input.fail()) {
        throw std::invalid_argument(std::string("无法恢复随机数状态: ") + name);
    }
    return rng;
}

} // namespace

std::string Game::serialize_state() const {
    json root;
    root["version"] = 1;
    root["options"] = {
        {"players", options_.player_count},
        {"initial_hp", options_.initial_hp},
        {"event_option", options_.event_option},
        {"select_order", static_cast<int>(options_.select_order)},
        {"score_mode", static_cast<int>(options_.score_mode)},
        {"seed", options_.seed},
    };
    root["event"] = static_cast<int>(event_);
    root["seed"] = seed_;
    root["round"] = round_;
    root["alive"] = alive_;
    root["phase"] = phase_key(phase_);

    json players = json::array();
    for (const auto& player : players_) {
        json board = json::array();
        for (int position = 1; position <= 19; ++position) {
            const auto& cell = player.board.cells()[static_cast<std::size_t>(position)];
            board.push_back(optional_card_to_json(cell));
        }
        players.push_back({
            {"hp", player.hp},
            {"never_lost", player.never_lost},
            {"out_round", player.out_round},
            {"board", board},
        });
    }
    root["players"] = players;

    json pool1 = json::array();
    for (const auto& card : pool1_) {
        pool1.push_back(card_to_json(card));
    }
    json pool2 = json::array();
    for (const auto& card : pool2_) {
        pool2.push_back(card_to_json(card));
    }
    root["pool1"] = pool1;
    root["pool1_pos"] = pool1_pos_;
    root["pool2"] = pool2;
    root["pool2_pos"] = pool2_pos_;

    root["rng"] = {
        {"pool2", rng_state_pool2()},
        {"battle", rng_state_battle()},
        {"selection_order", rng_state_selection_order()},
    };

    json fought_list = json::array();
    for (const auto& history : fought_list_) {
        json pairs = json::array();
        for (const auto& [first, second] : history) {
            pairs.push_back(json::array({first, second}));
        }
        fought_list.push_back(pairs);
    }
    root["fought_list"] = fought_list;
    root["initial_rate"] = initial_rate_;
    root["damage_rate"] = damage_rate_;
    root["fought_round"] = fought_round_;
    root["last_mirror"] = last_mirror_;

    root["next_card"] = optional_card_to_json(next_card_);
    json initial_cards = json::array();
    for (int player = 0; player < options_.player_count; ++player) {
        initial_cards.push_back(optional_card_to_json(initial_card(player)));
    }
    root["initial_cards"] = initial_cards;
    root["shared_card"] = optional_card_to_json(shared_card_);
    json selection_cards = json::array();
    for (const auto& card : selection_cards_) {
        selection_cards.push_back(card_to_json(card));
    }
    root["selection_cards"] = selection_cards;
    json selection_drawn_cards = json::array();
    for (const auto& card : selection_drawn_cards_) {
        selection_drawn_cards.push_back(card_to_json(card));
    }
    root["selection_all_cards"] = selection_drawn_cards;
    root["selection_remaining_indices"] = selection_card_indices_;
    json selection_picks = json::array();
    for (const auto& pick : selection_picks_) {
        selection_picks.push_back({
            {"player", pick.player},
            {"card_index", pick.card_index},
            {"position", pick.position},
        });
    }
    root["selection_records"] = selection_picks;
    root["selection_remaining"] = selection_remaining_;
    root["selection_order_at_start"] = selection_order_at_start_;
    root["bot_counter"] = bot_counter_;
    return root.dump();
}

Game Game::deserialize_state(const std::string& state) {
    const json root = json::parse(state);
    if (root.value("version", 0) != 1) {
        throw std::invalid_argument("不支持的状态版本");
    }

    Game game;
    const json& options = root.at("options");
    game.options_.player_count = options.value("players", 2);
    game.options_.initial_hp = options.value("initial_hp", 150);
    game.options_.event_option = options.value("event_option", 0);
    game.options_.select_order = static_cast<SelectOrder>(options.value("select_order", 1));
    game.options_.score_mode = static_cast<ScoreMode>(options.value("score_mode", 0));
    game.options_.seed = options.value("seed", std::string());
    game.event_ = static_cast<SpecialEvent>(root.at("event").get<int>());
    game.seed_ = root.value("seed", game.options_.seed);
    game.round_ = root.value("round", 0);
    game.alive_ = root.value("alive", game.options_.player_count);
    game.phase_ = phase_from_key(root.at("phase").get<std::string>());

    game.players_.clear();
    for (const auto& player_json : root.at("players")) {
        PlayerState player;
        player.hp = player_json.value("hp", game.options_.initial_hp);
        player.never_lost = player_json.value("never_lost", true);
        player.out_round = player_json.value("out_round", 0);
        const auto& board_json = player_json.at("board");
        if (board_json.size() != 19) {
            throw std::invalid_argument("棋盘数据必须包含 19 个格子");
        }
        for (int position = 1; position <= 19; ++position) {
            const auto card = optional_card_from_json(board_json.at(static_cast<std::size_t>(position - 1)));
            if (card.has_value()) {
                player.board.fill(position, *card);
            }
        }
        game.players_.push_back(std::move(player));
    }
    if (static_cast<int>(game.players_.size()) != game.options_.player_count) {
        throw std::invalid_argument("玩家数量与选项不一致");
    }

    for (const auto& card_json : root.at("pool1")) {
        game.pool1_.push_back(card_from_json(card_json));
    }
    game.pool1_pos_ = root.value("pool1_pos", std::size_t{0});
    for (const auto& card_json : root.at("pool2")) {
        game.pool2_.push_back(card_from_json(card_json));
    }
    game.pool2_pos_ = root.value("pool2_pos", std::size_t{0});

    const auto& rng = root.at("rng");
    game.pool2_rng_ = rng_from_string(rng.at("pool2").get<std::string>(), "pool2");
    game.battle_rng_ = rng_from_string(rng.at("battle").get<std::string>(), "battle");
    game.selection_order_rng_ =
        rng_from_string(rng.at("selection_order").get<std::string>(), "selection_order");

    for (const auto& history_json : root.at("fought_list")) {
        std::map<int, int> history;
        for (const auto& pair_json : history_json) {
            history[pair_json.at(0).get<int>()] = pair_json.at(1).get<int>();
        }
        game.fought_list_.push_back(std::move(history));
    }
    game.initial_rate_ = root.value("initial_rate", 1.0);
    game.damage_rate_ = root.value("damage_rate", game.initial_rate_);
    game.fought_round_ = root.value("fought_round", 0);
    game.last_mirror_ = root.value("last_mirror", -1);

    game.next_card_ = optional_card_from_json(root.at("next_card"));
    game.initial_cards_.assign(static_cast<std::size_t>(game.options_.player_count), std::nullopt);
    const auto& initial_cards = root.at("initial_cards");
    for (int player = 0; player < game.options_.player_count &&
                        static_cast<std::size_t>(player) < initial_cards.size();
         ++player) {
        game.initial_cards_[static_cast<std::size_t>(player)] =
            optional_card_from_json(initial_cards.at(static_cast<std::size_t>(player)));
    }
    game.shared_card_ = optional_card_from_json(root.at("shared_card"));
    game.selection_cards_.clear();
    for (const auto& card_json : root.at("selection_cards")) {
        game.selection_cards_.push_back(card_from_json(card_json));
    }
    game.selection_drawn_cards_.clear();
    if (root.contains("selection_all_cards") && root.at("selection_all_cards").is_array()) {
        for (const auto& card_json : root.at("selection_all_cards")) {
            game.selection_drawn_cards_.push_back(card_from_json(card_json));
        }
    }
    // States written before the full public selection row was exposed only
    // contain the remaining cards. Treat those as the visible row so an old
    // checkpoint can still resume without changing gameplay or RNG state.
    if (game.selection_drawn_cards_.empty() && !game.selection_cards_.empty()) {
        game.selection_drawn_cards_ = game.selection_cards_;
    }
    game.selection_card_indices_.clear();
    if (root.contains("selection_remaining_indices") &&
        root.at("selection_remaining_indices").is_array()) {
        for (const auto& index : root.at("selection_remaining_indices")) {
            game.selection_card_indices_.push_back(index.get<int>());
        }
    }
    if (game.selection_card_indices_.size() != game.selection_cards_.size()) {
        game.selection_card_indices_.resize(game.selection_cards_.size());
        std::iota(game.selection_card_indices_.begin(), game.selection_card_indices_.end(), 0);
    }
    game.selection_picks_.clear();
    if (root.contains("selection_records") && root.at("selection_records").is_array()) {
        for (const auto& pick : root.at("selection_records")) {
            game.selection_picks_.push_back({
                pick.value("player", -1),
                pick.value("card_index", -1),
                pick.value("position", 0),
            });
        }
    }
    game.selection_remaining_.clear();
    for (const auto& player : root.at("selection_remaining")) {
        game.selection_remaining_.push_back(player.get<int>());
    }
    game.selection_order_at_start_.clear();
    for (const auto& player : root.at("selection_order_at_start")) {
        game.selection_order_at_start_.push_back(player.get<int>());
    }
    game.bot_counter_ = root.value("bot_counter", uint64_t{0});
    game.log_.clear();
    return game;
}

} // namespace cloudcomb
