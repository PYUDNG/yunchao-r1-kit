#include "cloudcomb/bot.hpp"

#include <algorithm>
#include <random>
#include <stdexcept>

#include "cloudcomb/rng.hpp"

namespace cloudcomb {
namespace {

int line_potential(const Board& board) {
    int potential = 0;
    for (const auto& line : all_lines()) {
        const std::size_t direction = static_cast<std::size_t>(line.direction);
        bool compatible = true;
        int first_value = 0;
        int filled = 0;
        for (const int position : line.positions) {
            const Card* card = board.card_at(position);
            if (card == nullptr) {
                continue;
            }
            ++filled;
            const int value = card->points[direction];
            if (value != kWildValue) {
                if (first_value == 0) {
                    first_value = value;
                } else if (first_value != value) {
                    compatible = false;
                    break;
                }
            }
        }
        if (compatible && filled > 0 &&
            filled < static_cast<int>(line.positions.size())) {
            potential += filled * filled;
        }
    }
    return potential;
}

int value_potential(const Board& board) {
    int potential = 0;
    for (int index = 0; index < static_cast<int>(all_lines().size()); ++index) {
        const LineState state = board.line_state(index);
        if (state.complete || !state.compatible || state.filled == 0 ||
            state.matched_value == 0) {
            continue;
        }
        potential += state.filled * state.filled * state.matched_value;
    }
    return potential;
}

int first_empty_or_discard(const Board& board) {
    for (int position = 1; position <= 19; ++position) {
        if (board.card_at(position) == nullptr) {
            return position;
        }
    }
    return 0;
}

std::mt19937 bot_rng(const Game& game, uint64_t nonce, int player) {
    std::string seed = game.seed();
    seed += "|bot|" + std::to_string(nonce);
    seed += "|" + std::to_string(game.round());
    seed += "|" + std::to_string(static_cast<int>(game.phase()));
    seed += "|" + std::to_string(player);
    return make_rng(seed);
}

bool is_greedy_candidate_better(const MoveCandidate& left, const MoveCandidate& right) {
    if (left.new_total != right.new_total) {
        return left.new_total > right.new_total;
    }
    if (left.potential != right.potential) {
        return left.potential > right.potential;
    }
    if (left.filled_count != right.filled_count) {
        return left.filled_count > right.filled_count;
    }
    if (left.card_id != right.card_id) {
        return left.card_id < right.card_id;
    }
    return left.position < right.position;
}

} // namespace

MoveCandidate evaluate_board_candidate(const Board& board, SpecialEvent event, int card_id,
                                       const Card& card, int position) {
    const bool valuable_one = has_valuable_one(event);
    MoveCandidate candidate;
    candidate.card_id = card_id;
    candidate.position = position;
    candidate.discard = position == 0;
    candidate.new_total = board.total_score(valuable_one);
    candidate.new_base = board.base_score();
    candidate.new_bonus = valuable_one ? board.valuable_one_bonus() : 0;
    candidate.line_count = board.line_count();
    candidate.potential_before = line_potential(board);
    candidate.potential = line_potential(board);
    candidate.potential_delta = 0;
    candidate.value_potential_before = value_potential(board);
    candidate.value_potential_after = candidate.value_potential_before;
    candidate.value_potential_delta = 0;
    candidate.filled_count = board.filled_count();
    candidate.delta = 0;
    candidate.target_empty = false;

    if (position != 0) {
        Board trial = board;
        trial.fill(position, card);
        candidate.new_total = trial.total_score(valuable_one);
        candidate.new_base = trial.base_score();
        candidate.new_bonus = valuable_one ? trial.valuable_one_bonus() : 0;
        candidate.line_count = trial.line_count();
        candidate.potential = line_potential(trial);
        candidate.potential_delta = candidate.potential - candidate.potential_before;
        candidate.value_potential_after = value_potential(trial);
        candidate.value_potential_delta =
            candidate.value_potential_after - candidate.value_potential_before;
        candidate.filled_count = trial.filled_count();
        candidate.target_empty = board.card_at(position) == nullptr;

        for (int direction_index = 0; direction_index < 3; ++direction_index) {
            const Direction direction = static_cast<Direction>(direction_index);
            const int line_index = line_index_for(position, direction);
            if (line_index < 0) {
                continue;
            }
            const LineState before_state = board.line_state(line_index);
            const LineState after_state = trial.line_state(line_index);
            DirectionCandidateInfo& info =
                candidate.directions[static_cast<std::size_t>(direction_index)];
            info.line_index = line_index;
            info.line_length = before_state.length;
            info.filled_before = before_state.filled;
            info.filled_after = after_state.filled;
            info.value_counts_before = before_state.value_counts;
            info.value_counts_after = after_state.value_counts;
            info.wild_before = before_state.wild_count;
            info.wild_after = after_state.wild_count;
            info.card_value = card.point(direction);
            info.matched_before =
                before_state.compatible ? before_state.matched_value : 0;
            info.matched_after =
                after_state.compatible ? after_state.matched_value : 0;
            info.compatible_before = before_state.compatible;
            info.compatible_after = after_state.compatible;
            info.complete_before = before_state.complete;
            info.complete_after = after_state.complete;
            info.newly_complete = after_state.complete && !before_state.complete;
            info.breaks = before_state.compatible && before_state.filled > 0 &&
                          !after_state.compatible;
            info.all_wild_partial = after_state.compatible &&
                                    !after_state.complete && after_state.filled > 0 &&
                                    after_state.matched_value == 0;
            info.remaining = after_state.length - after_state.filled;
            if (after_state.compatible) {
                int effective_value = after_state.matched_value;
                if (effective_value == 0 && after_state.complete) {
                    effective_value = 10;
                }
                info.full_line_score = effective_value > 0
                                           ? after_state.length * effective_value
                                           : 0;
            }
        }
    }
    candidate.delta = candidate.new_total - board.total_score(valuable_one);
    return candidate;
}

namespace {

MoveCandidate evaluate_candidate(const Game& game, int player, int card_id, const Card& card,
                                 int position) {
    const PlayerState& player_state = game.players()[static_cast<std::size_t>(player)];
    return evaluate_board_candidate(player_state.board, game.event(), card_id, card, position);
}

std::vector<int> actors_for(const Game& game) {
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
    return actors;
}

} // namespace

std::vector<MoveCandidate> enumerate_moves(const Game& game, int player) {
    std::vector<MoveCandidate> candidates;
    if (game.is_over()) {
        throw std::invalid_argument("对局已经结束，无法分析");
    }
    if (player < 0 || player >= game.options().player_count) {
        throw std::invalid_argument("玩家编号无效");
    }
    if (!game.is_alive(player)) {
        throw std::invalid_argument("该玩家已经被淘汰");
    }

    if (game.phase() == Phase::Selection) {
        if (player != game.current_player()) {
            throw std::invalid_argument("当前不是该玩家的选牌回合");
        }
        const auto& cards = game.selection_cards();
        for (std::size_t card_index = 0; card_index < cards.size(); ++card_index) {
            for (int position = 0; position <= 19; ++position) {
                candidates.push_back(evaluate_candidate(
                    game, player, static_cast<int>(card_index + 1), cards[card_index], position));
            }
        }
    } else if (game.phase() == Phase::Initial || game.phase() == Phase::Normal) {
        const Card* card = game.card_for(player);
        if (card == nullptr) {
            throw std::invalid_argument("该玩家当前没有可用的牌");
        }
        for (int position = 0; position <= 19; ++position) {
            candidates.push_back(evaluate_candidate(game, player, 0, *card, position));
        }
    } else {
        throw std::invalid_argument("当前阶段无法分析行动");
    }

    std::sort(candidates.begin(), candidates.end(), is_greedy_candidate_better);
    return candidates;
}

bool is_valid_bot_name(const std::string& name) {
    return name == "random" || name == "greedy" || name == "timeout";
}

std::string normalize_bot_name(const std::string& name) {
    if (name == "random" || name == "随机") return "random";
    if (name == "greedy" || name == "贪心") return "greedy";
    if (name == "timeout" || name == "超时" || name == "超时自动") return "timeout";
    throw std::invalid_argument("未知的机器人类型: " + name);
}

std::vector<Action> choose_bot_actions(const Game& game, const std::vector<std::string>& bots,
                                       uint64_t nonce) {
    if (game.is_over()) {
        throw std::invalid_argument("对局已经结束");
    }
    std::vector<std::string> names(bots.begin(), bots.end());
    for (auto& name : names) {
        name = normalize_bot_name(name);
    }
    for (int player = static_cast<int>(names.size());
         player < game.options().player_count; ++player) {
        names.push_back("random");
    }

    std::vector<Action> actions;
    for (const int player : actors_for(game)) {
        const std::string& bot = names[static_cast<std::size_t>(player)];
        const PlayerState& player_state = game.players()[static_cast<std::size_t>(player)];
        if (game.phase() == Phase::Selection) {
            const std::size_t card_count = game.selection_cards().size();
            if (bot == "timeout") {
                actions.push_back(Action{player, 1, first_empty_or_discard(player_state.board)});
            } else if (bot == "random") {
                std::mt19937 rng = bot_rng(game, nonce, player);
                const uint32_t choice = rand_below(
                    rng, static_cast<uint32_t>(card_count * 20));
                actions.push_back(Action{player, static_cast<int>(choice / 20) + 1,
                                         static_cast<int>(choice % 20)});
            } else {
                const auto candidates = enumerate_moves(game, player);
                if (candidates.empty()) {
                    throw std::logic_error("选牌阶段没有可用的行动");
                }
                actions.push_back(Action{player, candidates.front().card_id,
                                         candidates.front().position});
            }
        } else {
            const int first_empty = first_empty_or_discard(player_state.board);
            if (bot == "timeout") {
                actions.push_back(Action{player, 0, first_empty});
            } else if (bot == "random") {
                std::mt19937 rng = bot_rng(game, nonce, player);
                actions.push_back(
                    Action{player, 0, static_cast<int>(rand_below(rng, 20))});
            } else {
                const auto candidates = enumerate_moves(game, player);
                if (candidates.empty()) {
                    throw std::logic_error("当前没有可用的行动");
                }
                actions.push_back(Action{player, 0, candidates.front().position});
            }
        }
    }
    return actions;
}

StepOutcome auto_step(Game& game, const std::vector<std::string>& bots) {
    if (game.is_over()) {
        return {false, "对局已经结束"};
    }
    try {
        for (const auto& bot : bots) {
            normalize_bot_name(bot);
        }
        const uint64_t nonce = game.bot_counter();
        game.set_bot_counter(nonce + 1);
        const auto actions = choose_bot_actions(game, bots, nonce);
        return game.apply(actions);
    } catch (const std::invalid_argument& error) {
        return {false, error.what()};
    }
}

StepOutcome auto_to_end(Game& game, const std::vector<std::string>& bots, int max_steps,
                        int* steps) {
    if (steps == nullptr) {
        throw std::invalid_argument("steps 不能为空");
    }
    *steps = 0;
    while (!game.is_over()) {
        if (*steps >= max_steps) {
            return {false, "超过最大步数 " + std::to_string(max_steps)};
        }
        const StepOutcome outcome = auto_step(game, bots);
        if (!outcome.ok) {
            return outcome;
        }
        ++*steps;
    }
    return {true, {}};
}

} // namespace cloudcomb
