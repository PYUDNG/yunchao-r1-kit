#include "cloudcomb/card.hpp"

#include <stdexcept>

namespace cloudcomb {

const char* event_key(SpecialEvent event) {
    switch (event) {
        case SpecialEvent::None: return "none";
        case SpecialEvent::BigComing: return "big_coming";
        case SpecialEvent::Polarization: return "polarization";
        case SpecialEvent::BigGone: return "big_gone";
        case SpecialEvent::Windfall: return "windfall";
        case SpecialEvent::Palette: return "palette";
        case SpecialEvent::ValuableOne: return "valuable_one";
        case SpecialEvent::Foresee: return "foresee";
        case SpecialEvent::AprilFool: return "april_fool";
        case SpecialEvent::Count: break;
    }
    return "unknown";
}

const char* event_display_name(SpecialEvent event) {
    switch (event) {
        case SpecialEvent::None: return "无";
        case SpecialEvent::BigComing: return "大的要来了";
        case SpecialEvent::Polarization: return "两极分化";
        case SpecialEvent::BigGone: return "大的没了";
        case SpecialEvent::Windfall: return "天降恩泽";
        case SpecialEvent::Palette: return "调色盘";
        case SpecialEvent::ValuableOne: return "有1吗";
        case SpecialEvent::Foresee: return "小透不算挂";
        case SpecialEvent::AprilFool: return "？？？";
        case SpecialEvent::Count: break;
    }
    return "未知";
}

const char* event_description(SpecialEvent event) {
    switch (event) {
        case SpecialEvent::None: return "无";
        case SpecialEvent::BigComing: return "大的要来了——卡池中没有1";
        case SpecialEvent::Polarization: return "两极分化——卡池中没有5";
        case SpecialEvent::BigGone: return "大的没了——卡池中没有9";
        case SpecialEvent::Windfall: return "天降恩泽——第一轮每人发一个癞子";
        case SpecialEvent::Palette: return "调色盘——卡池中添加大量癞子";
        case SpecialEvent::ValuableOne: return "有1吗——每行1额外加12分";
        case SpecialEvent::Foresee: return "小透不算挂——提前公布下一轮的卡";
        case SpecialEvent::AprilFool:
            return "？？？——天降恩泽、调色盘、有1吗、小透不算挂同时生效";
        case SpecialEvent::Count: break;
    }
    return "未知";
}

bool parse_event_key(std::string_view key, int* option) {
    if (key == "random") { *option = 0; return true; }
    if (key == "none") { *option = 1; return true; }
    if (key == "big_coming") { *option = 2; return true; }
    if (key == "polarization") { *option = 3; return true; }
    if (key == "big_gone") { *option = 4; return true; }
    if (key == "windfall") { *option = 5; return true; }
    if (key == "palette") { *option = 6; return true; }
    if (key == "valuable_one") { *option = 7; return true; }
    if (key == "foresee") { *option = 8; return true; }
    if (key == "april_fool" || key == "aprilfool" || key == "mystery") { *option = 9; return true; }
    if (key == "？？？" || key == "愚人节") { *option = 9; return true; }
    if (key == "无") { *option = 1; return true; }
    return false;
}

std::string event_option_key(int option) {
    if (option == 0) {
        return "random";
    }
    if (option < 1 || option > 9) {
        return "unknown";
    }
    return event_key(event_from_option(option));
}

std::string card_label(const Card& card) {
    if (card.is_wild()) {
        return "赖子";
    }
    return "\\" + std::to_string(card.points[0]) + " |" + std::to_string(card.points[1]) +
           " /" + std::to_string(card.points[2]);
}

int card_type_index(const Card& card) {
    if (card.is_wild()) {
        return kNormalCardTypeCount;
    }
    constexpr int values[kDirectionCount][3] = {
        {3, 4, 8},
        {1, 5, 9},
        {2, 6, 7},
    };
    int index = 0;
    for (int direction = 0; direction < kDirectionCount; ++direction) {
        int value_index = -1;
        for (int i = 0; i < 3; ++i) {
            if (card.point(direction) == values[direction][i]) {
                value_index = i;
                break;
            }
        }
        if (value_index < 0) {
            throw std::invalid_argument("card has an invalid value for its direction");
        }
        index = index * 3 + value_index;
    }
    return index;
}

const char* phase_key(Phase phase) {
    switch (phase) {
        case Phase::Initial: return "initial";
        case Phase::Normal: return "normal";
        case Phase::Selection: return "selection";
        case Phase::GameOver: return "game_over";
    }
    return "unknown";
}

std::string phase_display_name(Phase phase) {
    switch (phase) {
        case Phase::Initial: return "初始回合";
        case Phase::Normal: return "普通回合";
        case Phase::Selection: return "公共配牌阶段";
        case Phase::GameOver: return "对局结束";
    }
    return "未知";
}

} // namespace cloudcomb
