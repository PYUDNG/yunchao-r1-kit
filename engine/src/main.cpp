#include <iostream>
#include <iterator>
#include <string>

#include <nlohmann/json.hpp>

#include "cloudcomb/api.hpp"

namespace {

int serve() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        try {
            const auto request = nlohmann::json::parse(line);
            if (!request.is_object() || !request.contains("command") ||
                !request.at("command").is_string()) {
                std::cout << R"({"ok":false,"error":"serve 请求需要字符串 command"})" << "\n";
                std::cout.flush();
                continue;
            }
            const std::string command = request.at("command").get<std::string>();
            std::cout << cloudcomb::handle_command(command, request.dump()) << "\n";
        } catch (const std::exception& error) {
            nlohmann::json failure{{"ok", false}, {"error", error.what()}};
            std::cout << failure.dump() << "\n";
        }
        std::cout.flush();
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    if (argc < 2) {
        std::cerr << "usage: cloudcomb_cli <command>\n"
                     "commands: new_game, step, auto_step, auto_to_end, simulate, analyze, analyze_all,\n"
                     "          score_board,\n"
                     "          view_state, bot_action, bot_actions, serve\n";
        return 2;
    }
    const std::string command = argv[1];
    if (command == "serve") {
        return serve();
    }
    const std::string request((std::istreambuf_iterator<char>(std::cin)),
                              std::istreambuf_iterator<char>());
    std::cout << cloudcomb::handle_command(command, request) << "\n";
    return 0;
}
