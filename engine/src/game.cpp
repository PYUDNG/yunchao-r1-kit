#include "cloudcomb/game.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "cloudcomb/rng.hpp"

namespace cloudcomb {
namespace {

constexpr int kBoardPositions = 19;
constexpr double kE = 2.7182818284590452354;

std::string rng_to_string(const std::mt19937& rng) {
    std::ostringstream output;
    output << rng;
    return output.str();
}

} // namespace

Game::Game(const GameOptions& options) {
    initialize(options);
}

void Game::initialize(const GameOptions& input_options) {
    if (input_options.player_count < 2 || input_options.player_count > 8) {
        throw std::invalid_argument("玩家数量必须在 2~8 之间");
    }
    if (input_options.initial_hp < 50 || input_options.initial_hp > 1000) {
        throw std::invalid_argument("初始血量必须在 50~1000 之间");
    }
    if (input_options.event_option < 0 || input_options.event_option > 9) {
        throw std::invalid_argument("事件选项必须在 0~9 之间");
    }

    options_ = input_options;
    if (options_.seed.empty()) {
        std::random_device device;
        std::uniform_int_distribution<unsigned long long> distribution;
        options_.seed = std::to_string(distribution(device));
    }
    seed_ = options_.seed;

    std::mt19937 seed_generator = make_rng(seed_);
    std::mt19937 event_rng = make_sub_rng(seed_generator);
    std::mt19937 pool1_rng = make_sub_rng(seed_generator);
    pool2_rng_ = make_sub_rng(seed_generator);
    battle_rng_ = make_sub_rng(seed_generator);
    selection_order_rng_ = make_sub_rng(seed_generator);

    if (options_.event_option == 0) {
        const std::vector<SpecialEvent> pool = {
            SpecialEvent::None, SpecialEvent::None, SpecialEvent::None,
            SpecialEvent::None, SpecialEvent::None,
            SpecialEvent::BigComing, SpecialEvent::BigComing,
            SpecialEvent::Polarization, SpecialEvent::Polarization,
            SpecialEvent::BigGone, SpecialEvent::BigGone,
            SpecialEvent::Windfall, SpecialEvent::Windfall,
            SpecialEvent::Palette, SpecialEvent::Palette,
            SpecialEvent::ValuableOne, SpecialEvent::ValuableOne,
            SpecialEvent::Foresee, SpecialEvent::Foresee,
            SpecialEvent::AprilFool,
        };
        event_ = pool[rand_int(event_rng, 0, static_cast<uint32_t>(pool.size() - 1))];
    } else {
        event_ = event_from_option(options_.event_option);
    }

    players_.assign(static_cast<std::size_t>(options_.player_count), PlayerState{});
    for (auto& player : players_) {
        player.hp = options_.initial_hp;
        player.never_lost = true;
        player.out_round = 0;
    }
    alive_ = options_.player_count;
    round_ = 0;

    pool1_ = generate_base_cards(event_);
    pool1_.emplace_back(); // wild
    pool1_.emplace_back(); // wild
    if (has_colorful(event_)) {
        pool1_.emplace_back();
        pool1_.emplace_back();
        pool1_.emplace_back();
    }
    seeded_shuffle(pool1_.begin(), pool1_.end(), pool1_rng);

    pool2_ = generate_base_cards(event_);
    if (has_colorful(event_)) {
        pool2_.emplace_back();
        pool2_.emplace_back();
        pool2_.emplace_back();
    }
    seeded_shuffle(pool2_.begin(), pool2_.end(), pool2_rng_);
    pool1_pos_ = 0;
    pool2_pos_ = 0;

    initial_rate_ = cloudcomb::initial_damage_rate(options_.player_count);
    damage_rate_ = initial_rate_;
    fought_round_ = 0;
    last_mirror_ = -1;
    phase_ = Phase::GameOver;

    log_.push_back("本局特殊事件：" + std::string(event_description(event_)));
    start_new_round();
}

std::vector<Card> Game::generate_base_cards(SpecialEvent event) {
    std::vector<int> p0 = {3, 4, 8};
    std::vector<int> p1 = {1, 5, 9};
    const std::vector<int> p2 = {2, 6, 7};

    if (event == SpecialEvent::BigComing) {
        p1.erase(std::remove(p1.begin(), p1.end(), 1), p1.end());
    } else if (event == SpecialEvent::Polarization) {
        p1.erase(std::remove(p1.begin(), p1.end(), 5), p1.end());
    } else if (event == SpecialEvent::BigGone) {
        p1.erase(std::remove(p1.begin(), p1.end(), 9), p1.end());
    }

    std::vector<Card> cards;
    for (const int top_left : p0) {
        for (const int vertical : p1) {
            for (const int top_right : p2) {
                cards.emplace_back(top_left, vertical, top_right);
                cards.emplace_back(top_left, vertical, top_right);
            }
        }
    }
    return cards;
}

bool Game::is_selection_round(int round) {
    return round >= 8 && (round - 8) % 7 == 0;
}

bool Game::is_alive(int player) const {
    return player >= 0 && player < options_.player_count &&
           players_[static_cast<std::size_t>(player)].out_round == 0;
}

std::vector<int64_t> rank_scores_from_out_rounds(const std::vector<int>& out_rounds) {
    const std::size_t count = out_rounds.size();
    auto rank_value = [&](std::size_t player) -> int64_t {
        if (out_rounds[player] == 0) {
            return std::numeric_limits<int64_t>::max();
        }
        return static_cast<int64_t>(out_rounds[player]);
    };
    std::vector<int64_t> scores(count, 0);
    for (std::size_t player = 0; player < count; ++player) {
        const int64_t mine = rank_value(player);
        int worse = 0;
        int better = 0;
        for (std::size_t other = 0; other < count; ++other) {
            if (other == player) {
                continue;
            }
            const int64_t value = rank_value(other);
            if (value < mine) {
                ++worse;
            } else if (value > mine) {
                ++better;
            }
        }
        scores[player] = static_cast<int64_t>(worse - better) * 100;
    }
    return scores;
}

int base_card_count(SpecialEvent event) {
    int vertical_values = 3;
    if (event == SpecialEvent::BigComing || event == SpecialEvent::Polarization ||
        event == SpecialEvent::BigGone) {
        vertical_values = 2;
    }
    // Each of the 27 (or 18) combinations appears twice in the base pool.
    return 3 * vertical_values * 3 * 2;
}

int pool1_total(SpecialEvent event) {
    int count = base_card_count(event) + 2;
    if (has_colorful(event)) {
        count += 3;
    }
    return count;
}

int pool2_total(SpecialEvent event) {
    int count = base_card_count(event);
    if (has_colorful(event)) {
        count += 3;
    }
    return count;
}

double initial_damage_rate(int player_count) {
    return std::pow(kE, player_count / 6.0) / kE;
}

double damage_rate_for(int player_count, int fought_rounds) {
    const double initial = initial_damage_rate(player_count);
    if (initial < 1.0) {
        return std::min(initial * std::exp(fought_rounds * 0.22 / player_count), 1.0);
    }
    if (initial > 1.0) {
        return std::max(initial * std::exp(fought_rounds * -0.44 / player_count), 1.0);
    }
    return 1.0;
}

const std::optional<Card>& Game::initial_card(int player) const {
    static const std::optional<Card> empty;
    if (player < 0 || player >= options_.player_count) {
        return empty;
    }
    return initial_cards_[static_cast<std::size_t>(player)];
}

int Game::current_player() const {
    if (phase_ != Phase::Selection || selection_remaining_.empty()) {
        return -1;
    }
    return selection_remaining_.front();
}

const Card* Game::card_for(int player) const {
    if (phase_ == Phase::Initial) {
        const auto& card = initial_card(player);
        return card.has_value() ? &*card : nullptr;
    }
    if (phase_ == Phase::Normal) {
        return shared_card_.has_value() ? &*shared_card_ : nullptr;
    }
    return nullptr;
}

int64_t Game::total_score(int player) const {
    const auto& player_state = players_[static_cast<std::size_t>(player)];
    return player_state.board.total_score(has_valuable_one(event_));
}

int64_t Game::rank_score(int player) const {
    std::vector<int> out_rounds;
    out_rounds.reserve(players_.size());
    for (const auto& state : players_) {
        out_rounds.push_back(state.out_round);
    }
    return rank_scores_from_out_rounds(out_rounds)[static_cast<std::size_t>(player)];
}

int64_t Game::game_score(int player) const {
    if (options_.score_mode == ScoreMode::Score) {
        return total_score(player);
    }
    if (!is_over()) {
        return 0;
    }
    return rank_score(player);
}

int Game::pool1_remaining() const {
    return static_cast<int>(pool1_.size() - pool1_pos_);
}

int Game::pool2_remaining() const {
    return static_cast<int>(pool2_.size() - pool2_pos_);
}

int Game::pool1_initial_total() const {
    return pool1_total(event_);
}

int Game::pool2_initial_total() const {
    return pool2_total(event_);
}

Card Game::draw_from_pool1() {
    if (pool1_pos_ >= pool1_.size()) {
        throw std::logic_error("卡池1已耗尽，不能继续抽牌");
    }
    return pool1_[pool1_pos_++];
}

Card Game::draw_from_pool2() {
    if (pool2_pos_ >= pool2_.size()) {
        seeded_shuffle(pool2_.begin(), pool2_.end(), pool2_rng_);
        pool2_pos_ = 0;
    }
    return pool2_[pool2_pos_++];
}

std::vector<Card> Game::draw_balanced_cards(int count) {
    const uint32_t count_u = static_cast<uint32_t>(count);
    const uint32_t remaining_before = static_cast<uint32_t>(pool2_.size() - pool2_pos_);
    const uint32_t candidate_count = std::min(remaining_before, count_u * 3);
    if (candidate_count < count_u) {
        seeded_shuffle(pool2_.begin(), pool2_.end(), pool2_rng_);
        pool2_pos_ = 0;
    }

    const uint32_t remaining = static_cast<uint32_t>(pool2_.size() - pool2_pos_);
    const uint32_t draw_count = std::min(std::max(count_u * 3, count_u + 6), remaining);
    std::vector<Card> candidates;
    candidates.reserve(draw_count);
    for (uint32_t i = 0; i < draw_count; ++i) {
        candidates.push_back(pool2_[pool2_pos_++]);
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Card& a, const Card& b) { return a.sum() < b.sum(); });

    int best_spread = std::numeric_limits<int>::max();
    std::size_t best_start = 0;
    for (std::size_t i = 0; i + static_cast<std::size_t>(count) <= candidates.size(); ++i) {
        const int spread = candidates[i + static_cast<std::size_t>(count) - 1].sum() -
                           candidates[i].sum();
        if (spread < best_spread) {
            best_spread = spread;
            best_start = i;
        }
    }

    std::vector<Card> result(candidates.begin() + static_cast<std::ptrdiff_t>(best_start),
                             candidates.begin() + static_cast<std::ptrdiff_t>(best_start + count));

    std::vector<Card> unused;
    unused.reserve(candidates.size() - static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (i < best_start || i >= best_start + static_cast<std::size_t>(count)) {
            unused.push_back(candidates[i]);
        }
    }

    const std::size_t insert_position = pool2_pos_;
    pool2_.insert(pool2_.begin() + static_cast<std::ptrdiff_t>(insert_position),
                  unused.begin(), unused.end());
    pool2_pos_ = insert_position;

    seeded_shuffle(result.begin(), result.end(), pool2_rng_);
    return result;
}

void Game::prepare_initial_round() {
    phase_ = Phase::Initial;
    shared_card_.reset();
    selection_cards_.clear();
    selection_drawn_cards_.clear();
    selection_card_indices_.clear();
    selection_picks_.clear();
    selection_remaining_.clear();
    selection_order_at_start_.clear();
    initial_cards_.assign(static_cast<std::size_t>(options_.player_count), std::nullopt);

    std::vector<int> alive_players;
    for (int player = 0; player < options_.player_count; ++player) {
        if (is_alive(player)) {
            alive_players.push_back(player);
        }
    }

    if (has_windfall(event_)) {
        for (const int player : alive_players) {
            initial_cards_[static_cast<std::size_t>(player)] = Card();
        }
        log_.push_back("初始回合：天降恩泽生效，每名存活玩家获得一张赖子");
        return;
    }

    std::vector<Card> balanced = draw_balanced_cards(static_cast<int>(alive_players.size()));
    if (options_.select_order == SelectOrder::Sequential) {
        std::sort(balanced.begin(), balanced.end(), [](const Card& lhs, const Card& rhs) {
            if (lhs.sum() != rhs.sum()) return lhs.sum() < rhs.sum();
            if (lhs.point(1) != rhs.point(1)) return lhs.point(1) < rhs.point(1);
            if (lhs.point(0) != rhs.point(0)) return lhs.point(0) < rhs.point(0);
            return lhs.point(2) < rhs.point(2);
        });
    }
    for (std::size_t i = 0; i < alive_players.size(); ++i) {
        initial_cards_[static_cast<std::size_t>(alive_players[i])] = balanced[i];
    }
    log_.push_back("初始回合：完成发牌（各玩家的初始牌见界面）");
}

void Game::prepare_normal_round() {
    phase_ = Phase::Normal;
    initial_cards_.assign(static_cast<std::size_t>(options_.player_count), std::nullopt);
    selection_cards_.clear();
    selection_drawn_cards_.clear();
    selection_card_indices_.clear();
    selection_picks_.clear();
    selection_remaining_.clear();
    selection_order_at_start_.clear();
    shared_card_ = draw_from_pool1();

    if (has_foresee(event_)) {
        if (pool1_pos_ < pool1_.size()) {
            next_card_ = pool1_[pool1_pos_];
        } else {
            next_card_.reset();
        }
    } else {
        next_card_.reset();
    }
}

void Game::prepare_selection_round() {
    phase_ = Phase::Selection;
    shared_card_.reset();
    initial_cards_.assign(static_cast<std::size_t>(options_.player_count), std::nullopt);
    selection_cards_.clear();
    selection_drawn_cards_.clear();
    selection_card_indices_.clear();
    selection_picks_.clear();
    selection_remaining_.clear();
    selection_order_at_start_.clear();

    std::vector<int> order;
    for (int player = 0; player < options_.player_count; ++player) {
        if (is_alive(player)) {
            order.push_back(player);
        }
    }
    if (options_.select_order == SelectOrder::Random) {
        seeded_shuffle(order.begin(), order.end(), selection_order_rng_);
    }
    std::stable_sort(order.begin(), order.end(), [this](int lhs, int rhs) {
        const auto& left = players_[static_cast<std::size_t>(lhs)];
        const auto& right = players_[static_cast<std::size_t>(rhs)];
        if (left.hp != right.hp) {
            return left.hp < right.hp;
        }
        return total_score(lhs) < total_score(rhs);
    });

    selection_order_at_start_ = order;
    selection_remaining_ = order;
    for (std::size_t i = 0; i < order.size() + 1; ++i) {
        selection_cards_.push_back(draw_from_pool2());
    }
    selection_drawn_cards_ = selection_cards_;
    selection_card_indices_.resize(selection_cards_.size());
    std::iota(selection_card_indices_.begin(), selection_card_indices_.end(), 0);

    std::string order_text;
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (i != 0) {
            order_text += " → ";
        }
        order_text += "玩家 " + std::to_string(order[i] + 1);
    }
    log_.push_back("第" + std::to_string(round_) + "回合：公共配牌阶段，选牌顺序：" + order_text);
    if (!selection_remaining_.empty()) {
        log_.push_back("请玩家 " + std::to_string(selection_remaining_.front() + 1) + " 选择");
    }
}

void Game::start_new_round() {
    ++round_;
    if (pool1_pos_ >= pool1_.size() && !is_selection_round(round_) && round_ > 1) {
        log_.push_back("卡池耗尽，游戏结束！");
        finish_game();
        return;
    }
    if (is_selection_round(round_)) {
        prepare_selection_round();
    } else if (round_ == 1) {
        prepare_initial_round();
    } else {
        prepare_normal_round();
    }
}

int Game::find_first_empty(const Board& board) const {
    for (int position = 1; position <= kBoardPositions; ++position) {
        if (board.card_at(position) == nullptr) {
            return position;
        }
    }
    return 0;
}

void Game::apply_initial_or_normal(const std::vector<Action>& actions) {
    std::map<int, Action> by_player;
    for (const auto& action : actions) {
        if (action.player < 0 || action.player >= options_.player_count) {
            throw std::invalid_argument("行动中的玩家编号无效");
        }
        if (!is_alive(action.player)) {
            throw std::invalid_argument("已被淘汰的玩家不能行动");
        }
        if (by_player.count(action.player) != 0) {
            throw std::invalid_argument("同一个玩家提交了多个行动");
        }
        if (action.position < 0 || action.position > kBoardPositions) {
            throw std::invalid_argument("放置位置必须在 0~19 之间");
        }
        if (action.card != 0) {
            throw std::invalid_argument("初始/普通回合的行动不能指定卡牌编号");
        }
        by_player.emplace(action.player, action);
    }
    if (static_cast<int>(by_player.size()) != alive_) {
        throw std::invalid_argument("所有存活玩家都必须提交行动");
    }

    if (phase_ == Phase::Initial) {
        log_.push_back("第" + std::to_string(round_) +
                       "回合：初始回合（所有存活玩家提交后统一公开）");
    } else {
        log_.push_back("第" + std::to_string(round_) + "回合：本回合公共牌为 " +
                       (shared_card_.has_value() ? card_label(*shared_card_) : "未知") +
                       "（所有存活玩家提交后统一公开）");
    }

    for (const auto& [player, action] : by_player) {
        const Card card = (phase_ == Phase::Initial)
                              ? *initial_cards_[static_cast<std::size_t>(player)]
                              : *shared_card_;
        auto& player_state = players_[static_cast<std::size_t>(player)];
        if (action.position == 0) {
            log_.push_back("玩家 " + std::to_string(player + 1) + " 弃牌");
            continue;
        }
        const int64_t before = total_score(player);
        player_state.board.fill(action.position, card);
        const int64_t after = total_score(player);
        log_.push_back("玩家 " + std::to_string(player + 1) + " 将牌放到位置 " +
                       std::to_string(action.position) + "（总分 " + std::to_string(before) +
                       " → " + std::to_string(after) + "）");
    }

    after_placement();
}

void Game::apply_selection(const Action& action) {
    if (selection_remaining_.empty()) {
        throw std::invalid_argument("当前没有等待选牌的玩家");
    }
    const int current = selection_remaining_.front();
    if (action.player != current) {
        throw std::invalid_argument("尚未轮到该玩家选牌");
    }
    if (action.card < 1 || static_cast<std::size_t>(action.card) > selection_cards_.size()) {
        throw std::invalid_argument("选牌编号无效");
    }
    if (action.position < 0 || action.position > kBoardPositions) {
        throw std::invalid_argument("放置位置必须在 0~19 之间");
    }

    const std::size_t chosen = static_cast<std::size_t>(action.card - 1);
    const int original_index = selection_card_indices_[chosen];
    const Card card = selection_cards_[chosen];
    selection_cards_.erase(selection_cards_.begin() + static_cast<std::ptrdiff_t>(chosen));
    selection_card_indices_.erase(selection_card_indices_.begin() +
                                  static_cast<std::ptrdiff_t>(chosen));
    selection_picks_.push_back({action.player, original_index, action.position});
    selection_remaining_.erase(selection_remaining_.begin());

    auto& player_state = players_[static_cast<std::size_t>(action.player)];
    if (action.position == 0) {
        log_.push_back("第" + std::to_string(round_) + "回合[公共配牌阶段]：玩家 " +
                       std::to_string(action.player + 1) + " 选择第 " +
                       std::to_string(action.card) + " 张牌 " + card_label(card) + " 并弃牌");
    } else {
        const int64_t before = total_score(action.player);
        player_state.board.fill(action.position, card);
        const int64_t after = total_score(action.player);
        log_.push_back("第" + std::to_string(round_) + "回合[公共配牌阶段]：玩家 " +
                       std::to_string(action.player + 1) + " 选择第 " +
                       std::to_string(action.card) + " 张牌 " + card_label(card) + "，放到位置 " +
                       std::to_string(action.position) + "（总分 " + std::to_string(before) +
                       " → " + std::to_string(after) + "）");
    }

    if (selection_remaining_.empty()) {
        log_.push_back("公共配牌结束，剩余 1 张牌已永久弃掉");
        after_placement();
    }
}

StepOutcome Game::apply(const std::vector<Action>& actions) {
    if (phase_ == Phase::GameOver) {
        return {false, "对局已经结束"};
    }
    try {
        if (phase_ == Phase::Selection) {
            if (actions.size() != 1) {
                return {false, "选牌阶段一次只能提交一名玩家的行动"};
            }
            apply_selection(actions.front());
        } else {
            apply_initial_or_normal(actions);
        }
    } catch (const std::invalid_argument& error) {
        return {false, error.what()};
    }
    return {true, {}};
}

void Game::do_battle() {
    if (alive_ <= 1) {
        return;
    }
    if (round_ <= 2 || phase_ == Phase::Selection) {
        log_.push_back("本轮不进行玩家对战");
        return;
    }

    std::vector<int> alive_players;
    for (int player = 0; player < options_.player_count; ++player) {
        if (is_alive(player)) {
            alive_players.push_back(player);
        }
    }

    int min_round = (alive_ + 1) / 2 - 1;
    if (alive_ == 2) {
        min_round = 0;
    }
    while (static_cast<int>(fought_list_.size()) > min_round) {
        fought_list_.erase(fought_list_.begin());
    }

    std::map<int, int> fight_map;
    std::vector<int> list = alive_players;
    const int max_attempts = 100;
    int attempts = 0;
    bool retry = false;
    do {
        retry = false;
        fight_map.clear();
        seeded_shuffle(list.begin(), list.end(), battle_rng_);
        for (std::size_t i = 0; i + 1 < list.size(); i += 2) {
            for (const auto& history : fought_list_) {
                const auto it1 = history.find(list[i]);
                if (it1 != history.end() && it1->second == list[i + 1]) {
                    retry = true;
                    break;
                }
                const auto it2 = history.find(list[i + 1]);
                if (it2 != history.end() && it2->second == list[i]) {
                    retry = true;
                    break;
                }
            }
            if (retry) {
                break;
            }
            fight_map[list[i]] = list[i + 1];
        }
    } while (retry && ++attempts < max_attempts);

    fought_list_.push_back(fight_map);
    while (static_cast<int>(fought_list_.size()) > min_round) {
        fought_list_.erase(fought_list_.begin());
    }

    for (const auto& entry : fight_map) {
        process_battle(entry.first, entry.second, false);
    }

    if (list.size() % 2 == 1) {
        const int solo = list.back();
        int mirror = -1;
        int mirror_attempts = 0;
        do {
            mirror = list[rand_int(battle_rng_, 0, static_cast<uint32_t>(list.size() - 2))];
        } while (mirror == last_mirror_ && ++mirror_attempts < 20);
        last_mirror_ = mirror;
        process_battle(solo, mirror, true);
    }

    ++fought_round_;
    damage_rate_ = damage_rate_for(options_.player_count, fought_round_);
}

void Game::process_battle(int pid1, int pid2, bool mirror) {
    const int64_t score1 = total_score(pid1);
    const int64_t score2 = total_score(pid2);
    const int compare = (score1 > score2) ? 1 : (score1 < score2 ? -1 : 0);
    int32_t damage = static_cast<int32_t>((score1 - score2) * damage_rate_);
    std::string suffix2 = mirror ? "（镜像）" : "";

    if (compare > 0) {
        if (!mirror) {
            auto& loser = players_[static_cast<std::size_t>(pid2)];
            loser.never_lost = false;
            loser.hp -= damage;
            suffix2 = "（-" + std::to_string(damage) + "）";
        }
    } else if (compare < 0) {
        damage = std::abs(damage);
        auto& loser = players_[static_cast<std::size_t>(pid1)];
        loser.never_lost = false;
        loser.hp -= damage;
    } else if (!mirror) {
        suffix2 = "（0）";
    }

    std::string message = "玩家 " + std::to_string(pid1 + 1);
    if (compare < 0) {
        message += "（-" + std::to_string(std::abs(damage)) + "）";
    }
    message += " vs 玩家 " + std::to_string(pid2 + 1) + suffix2;
    log_.push_back(message);
}

void Game::eliminate_after_battle() {
    for (int player = 0; player < options_.player_count; ++player) {
        auto& state = players_[static_cast<std::size_t>(player)];
        if (state.out_round != 0 || state.hp > 0) {
            continue;
        }
        --alive_;
        state.out_round = round_;
        log_.push_back("玩家 " + std::to_string(player + 1) + " 已被淘汰！（第" +
                       std::to_string(round_) + "回合）");
    }
}

void Game::finish_game() {
    if (phase_ == Phase::GameOver) {
        return;
    }
    phase_ = Phase::GameOver;
    if (alive_ == 1) {
        for (int player = 0; player < options_.player_count; ++player) {
            if (is_alive(player)) {
                log_.push_back("游戏结束，恭喜胜者：玩家 " + std::to_string(player + 1) + "！");
                break;
            }
        }
    } else {
        log_.push_back("游戏结束");
    }
}

void Game::after_placement() {
    do_battle();
    eliminate_after_battle();
    if (alive_ <= 1) {
        finish_game();
        return;
    }
    start_new_round();
}

std::string Game::rng_state_pool2() const {
    return rng_to_string(pool2_rng_);
}

std::string Game::rng_state_battle() const {
    return rng_to_string(battle_rng_);
}

std::string Game::rng_state_selection_order() const {
    return rng_to_string(selection_order_rng_);
}

} // namespace cloudcomb
