#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "cloudcomb/card.hpp"

namespace cloudcomb {

struct ScoreResult {
    int base_score = 0;
    int line_count = 0;
    int score_delta = 0;
};

struct LineDefinition {
    Direction direction;
    std::vector<int> positions; // board positions 1..19
};

// The 15 complete lines, in lgtbot's k_all_lines order.
const std::vector<LineDefinition>& all_lines();
// Returns the line containing a position for one direction, or -1 if absent.
int line_index_for(int position, Direction direction);

struct LineBreakdown {
    int index = 0;
    Direction direction = Direction::TopLeft;
    std::vector<int> positions;
    int filled = 0; // number of occupied cells on this line
    bool compatible = true; // non-wild values seen so far agree
    bool complete = false;
    int matched_value = 0; // 0 for an all-wild line
    int score = 0;
    bool complete_one = false; // complete line whose unified value is 1
};

struct BoardBreakdown {
    int base_score = 0;
    int line_count = 0;
    int valuable_one_bonus = 0;
    int total_score = 0;
    std::vector<LineBreakdown> lines;
};

// Composition of one line, independent of whether it is complete.  The three
// value counts follow the direction's fixed digit set:
//   "\" -> {3,4,8}, "|" -> {1,5,9}, "/" -> {2,6,7}.
struct LineState {
    int index = 0;
    Direction direction = Direction::TopLeft;
    int length = 0;
    int filled = 0;
    int wild_count = 0;
    std::array<int, 3> value_counts{0, 0, 0};
    bool compatible = true;
    bool complete = false;
    int matched_value = 0;
    int score = 0;
};

class Board {
  public:
    Board();

    void clear();
    bool has_empty() const;
    bool is_full() const;
    const Card* card_at(int position) const; // position 1..19, nullptr when empty

    // Fills the first empty position (positions 1..19). Returns {0, unchanged}
    // when the board is full, matching lgtbot's SeqFill guard.
    std::pair<int, ScoreResult> seq_fill(const Card& card);
    // Places/replaces a card and rescoring the whole board.
    ScoreResult fill(int position, const Card& card);

    // Recomputes base score / line count from the current cells.
    ScoreResult rescore();

    int base_score() const { return base_score_; }
    int line_count() const { return line_count_; }
    int filled_count() const;
    int valuable_one_bonus() const;
    int total_score(bool valuable_one_event) const;

    std::vector<int> completed_lines() const;
    BoardBreakdown breakdown(bool valuable_one_event) const;
    LineState line_state(int line_index) const;

    const std::array<std::optional<Card>, 20>& cells() const { return cells_; }

  private:
    std::array<std::optional<Card>, 20> cells_{};
    int base_score_ = 0;
    int line_count_ = 0;
};

} // namespace cloudcomb
