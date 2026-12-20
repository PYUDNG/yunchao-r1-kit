#pragma once

#include <string>

namespace cloudcomb {

// Handles one engine CLI request. The command is one of:
//   new_game, step, auto_step, auto_to_end, simulate, analyze, analyze_all, score_board,
//   view_state, bot_action, bot_actions
// The request body is JSON; the return value is a JSON response. Expected
// domain errors are returned as {"ok":false,"error":"..."} rather than thrown.
std::string handle_command(const std::string& command, const std::string& request_json);

} // namespace cloudcomb
