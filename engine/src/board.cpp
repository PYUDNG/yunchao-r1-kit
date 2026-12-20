#include "cloudcomb/board.hpp"

#include <algorithm>
#include <cassert>

namespace cloudcomb {

const std::vector<LineDefinition>& all_lines() {
    static const std::vector<LineDefinition> lines = {
        // Direction "\" (top-left to bottom-right)
        {Direction::TopLeft, {8, 13, 17}},
        {Direction::TopLeft, {4, 9, 14, 18}},
        {Direction::TopLeft, {1, 5, 10, 15, 19}},
        {Direction::TopLeft, {2, 6, 11, 16}},
        {Direction::TopLeft, {3, 7, 12}},
        // Vertical columns
        {Direction::Vertical, {1, 2, 3}},
        {Direction::Vertical, {4, 5, 6, 7}},
        {Direction::Vertical, {8, 9, 10, 11, 12}},
        {Direction::Vertical, {13, 14, 15, 16}},
        {Direction::Vertical, {17, 18, 19}},
        // Direction "/" (top-right to bottom-left)
        {Direction::TopRight, {1, 4, 8}},
        {Direction::TopRight, {2, 5, 9, 13}},
        {Direction::TopRight, {3, 6, 10, 14, 17}},
        {Direction::TopRight, {7, 11, 15, 18}},
        {Direction::TopRight, {12, 16, 19}},
    };
    return lines;
}

namespace {

constexpr int kDirectionValues[3][3] = {
    {3, 4, 8},
    {1, 5, 9},
    {2, 6, 7},
};

int direction_value_index(Direction direction, int value) {
    const auto& values = kDirectionValues[static_cast<std::size_t>(direction)];
    for (int index = 0; index < 3; ++index) {
        if (values[index] == value) {
            return index;
        }
    }
    return -1;
}

} // namespace

int line_index_for(int position, Direction direction) {
    int index = 0;
    for (const auto& line : all_lines()) {
        if (line.direction == direction &&
            std::find(line.positions.begin(), line.positions.end(), position) !=
                line.positions.end()) {
            return index;
        }
        ++index;
    }
    return -1;
}

Board::Board() = default;

void Board::clear() {
    cells_.fill(std::nullopt);
    base_score_ = 0;
    line_count_ = 0;
}

bool Board::has_empty() const {
    for (int position = 1; position <= 19; ++position) {
        if (!cells_[static_cast<std::size_t>(position)].has_value()) {
            return true;
        }
    }
    return false;
}

bool Board::is_full() const {
    return !has_empty();
}

const Card* Board::card_at(int position) const {
    if (position < 1 || position > 19) {
        return nullptr;
    }
    const auto& cell = cells_[static_cast<std::size_t>(position)];
    return cell.has_value() ? &*cell : nullptr;
}

int Board::filled_count() const {
    int count = 0;
    for (int position = 1; position <= 19; ++position) {
        count += cells_[static_cast<std::size_t>(position)].has_value() ? 1 : 0;
    }
    return count;
}

std::pair<int, ScoreResult> Board::seq_fill(const Card& card) {
    for (int position = 1; position <= 19; ++position) {
        if (!cells_[static_cast<std::size_t>(position)].has_value()) {
            cells_[static_cast<std::size_t>(position)] = card;
            return {position, rescore()};
        }
    }
    return {0, ScoreResult{base_score_, line_count_, 0}};
}

ScoreResult Board::fill(int position, const Card& card) {
    assert(position >= 1 && position <= 19);
    cells_[static_cast<std::size_t>(position)] = card;
    return rescore();
}

ScoreResult Board::rescore() {
    const int old_score = base_score_;
    base_score_ = 0;
    line_count_ = 0;
    for (const auto& line : all_lines()) {
        const LineBreakdown result = [&]() {
            LineBreakdown breakdown;
            breakdown.positions = line.positions;
            breakdown.direction = line.direction;
            const std::size_t direction = static_cast<std::size_t>(line.direction);
            bool all_filled = true;
            int matched = 0;
            for (const int position : line.positions) {
                const auto& cell = cells_[static_cast<std::size_t>(position)];
                if (!cell.has_value()) {
                    all_filled = false;
                    break;
                }
                const int value = cell->points[direction];
                if (value != kWildValue) {
                    if (matched == 0) {
                        matched = value;
                    } else if (matched != value) {
                        all_filled = false;
                        break;
                    }
                }
            }
            if (!all_filled) {
                breakdown.complete = false;
                return breakdown;
            }
            breakdown.complete = true;
            breakdown.matched_value = matched;
            const int line_length = static_cast<int>(line.positions.size());
            breakdown.score = (matched == 0 ? 10 : matched) * line_length;
            breakdown.complete_one = matched == 1;
            return breakdown;
        }();

        if (result.complete) {
            ++line_count_;
            base_score_ += result.score;
        }
    }
    return ScoreResult{base_score_, line_count_, base_score_ - old_score};
}

int Board::valuable_one_bonus() const {
    int bonus = 0;
    for (const auto& line : all_lines()) {
        const std::size_t direction = static_cast<std::size_t>(line.direction);
        bool complete = true;
        int matched = 0;
        for (const int position : line.positions) {
            const auto& cell = cells_[static_cast<std::size_t>(position)];
            if (!cell.has_value()) {
                complete = false;
                break;
            }
            const int value = cell->points[direction];
            if (value != kWildValue) {
                if (matched == 0) {
                    matched = value;
                } else if (matched != value) {
                    complete = false;
                    break;
                }
            }
        }
        if (complete && matched == 1) {
            bonus += 12;
        }
    }
    return bonus;
}

int Board::total_score(bool valuable_one_event) const {
    return base_score_ + (valuable_one_event ? valuable_one_bonus() : 0);
}

std::vector<int> Board::completed_lines() const {
    std::vector<int> result;
    const auto breakdown_value = breakdown(false);
    for (const auto& line : breakdown_value.lines) {
        if (line.complete) {
            result.push_back(line.index);
        }
    }
    return result;
}

BoardBreakdown Board::breakdown(bool valuable_one_event) const {
    BoardBreakdown result;
    result.base_score = base_score_;
    result.line_count = line_count_;
    int index = 0;
    for (int line_index = 0; line_index < static_cast<int>(all_lines().size());
         ++line_index) {
        const LineState state = line_state(line_index);
        LineBreakdown breakdown;
        breakdown.index = index;
        breakdown.direction = state.direction;
        breakdown.positions = all_lines()[static_cast<std::size_t>(line_index)].positions;
        breakdown.filled = state.filled;
        breakdown.compatible = state.compatible;
        breakdown.complete = state.complete;
        breakdown.matched_value = state.matched_value;
        breakdown.score = state.score;
        breakdown.complete_one = state.complete && state.matched_value == 1;
        result.lines.push_back(std::move(breakdown));
        ++index;
    }
    result.valuable_one_bonus = valuable_one_event ? valuable_one_bonus() : 0;
    result.total_score = result.base_score + result.valuable_one_bonus;
    return result;
}

LineState Board::line_state(int line_index) const {
    if (line_index < 0 || line_index >= static_cast<int>(all_lines().size())) {
        return {};
    }
    const auto& line = all_lines()[static_cast<std::size_t>(line_index)];
    LineState state;
    state.index = line_index;
    state.direction = line.direction;
    state.length = static_cast<int>(line.positions.size());
    const auto direction = static_cast<std::size_t>(line.direction);
    for (const int position : line.positions) {
        const auto& cell = cells_[static_cast<std::size_t>(position)];
        if (!cell.has_value()) {
            continue;
        }
        ++state.filled;
        const int value = cell->points[direction];
        if (value == kWildValue) {
            ++state.wild_count;
            continue;
        }
        const int value_index = direction_value_index(line.direction, value);
        if (value_index >= 0) {
            ++state.value_counts[static_cast<std::size_t>(value_index)];
        }
    }
    int distinct = 0;
    int matched = 0;
    for (int index = 0; index < 3; ++index) {
        if (state.value_counts[static_cast<std::size_t>(index)] > 0) {
            ++distinct;
            matched = kDirectionValues[direction][index];
        }
    }
    state.compatible = distinct <= 1;
    state.complete = state.compatible && state.filled == state.length;
    state.matched_value = state.compatible ? matched : 0;
    state.score = state.complete
                      ? (state.matched_value == 0 ? 10 : state.matched_value) * state.length
                      : 0;
    return state;
}

} // namespace cloudcomb
