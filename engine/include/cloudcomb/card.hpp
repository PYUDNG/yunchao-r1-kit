#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace cloudcomb {

constexpr int kWildValue = 10;
constexpr int kDirectionCount = 3;
constexpr int kNormalCardTypeCount = 27;
constexpr int kCardTypeCount = 28;

// Direction order matches lgtbot's Direct enum and the three numbers on a brick:
// 0 = "\" (top-left to bottom-right), 1 = "|" (vertical), 2 = "/" (top-right to bottom-left).
enum class Direction : int {
    TopLeft = 0,
    Vertical = 1,
    TopRight = 2,
};

struct Card {
    std::array<int, kDirectionCount> points{10, 10, 10};

    Card() = default;
    Card(int top_left, int vertical, int top_right)
        : points{top_left, vertical, top_right} {}

    int point(Direction direction) const { return points[static_cast<int>(direction)]; }
    int point(int direction) const { return points[static_cast<std::size_t>(direction)]; }
    int sum() const { return points[0] + points[1] + points[2]; }
    bool is_wild() const { return points[0] == 10 && points[1] == 10 && points[2] == 10; }

    bool operator==(const Card& other) const { return points == other.points; }
    bool operator!=(const Card& other) const { return !(*this == other); }
};

// The enum values follow lgtbot's SpecialEvent order.
enum class SpecialEvent : int {
    None = 0,
    BigComing = 1,
    Polarization = 2,
    BigGone = 3,
    Windfall = 4,
    Palette = 5,
    ValuableOne = 6,
    Foresee = 7,
    AprilFool = 8,
    Count = 9,
};

inline bool has_windfall(SpecialEvent event) {
    return event == SpecialEvent::Windfall || event == SpecialEvent::AprilFool;
}

inline bool has_colorful(SpecialEvent event) {
    return event == SpecialEvent::Palette || event == SpecialEvent::AprilFool;
}

inline bool has_valuable_one(SpecialEvent event) {
    return event == SpecialEvent::ValuableOne || event == SpecialEvent::AprilFool;
}

inline bool has_foresee(SpecialEvent event) {
    return event == SpecialEvent::Foresee || event == SpecialEvent::AprilFool;
}

// Option value used by lgtbot's "事件" option: 0 = random, 1..9 = SpecialEvent + 1.
inline SpecialEvent event_from_option(int option) {
    if (option < 1 || option > 9) {
        return SpecialEvent::None;
    }
    return static_cast<SpecialEvent>(option - 1);
}

// English stable key used by the JSON API / workbench.
const char* event_key(SpecialEvent event);
// Chinese display name, matching lgtbot's SpecialEventShortName (AprilFool is "？？？").
const char* event_display_name(SpecialEvent event);
// Chinese long description, matching lgtbot's SpecialEventName where useful.
const char* event_description(SpecialEvent event);
// Parses 0 = random and keys accepted by the API. Returns false for unknown keys.
bool parse_event_key(std::string_view key, int* option);
// Returns "random" for option 0, otherwise event_key(event_from_option(option)).
std::string event_option_key(int option);
// Human-readable card label used in engine logs: "赖子" or "\3 |1 /2".
std::string card_label(const Card& card);
// Stable type index for feature/state encoding: 27 normal cards in
// (backslash, vertical, slash) lexicographic value order, then 27 = wild.
int card_type_index(const Card& card);

enum class SelectOrder : int {
    Random = 0,
    Sequential = 1,
};

enum class ScoreMode : int {
    Rank = 0,
    Score = 1,
};

enum class Phase {
    Initial,
    Normal,
    Selection,
    GameOver,
};

const char* phase_key(Phase phase);
std::string phase_display_name(Phase phase);

} // namespace cloudcomb
