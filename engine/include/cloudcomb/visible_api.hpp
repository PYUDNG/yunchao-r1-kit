#pragma once

#include <string>

#include <nlohmann/json.hpp>

namespace cloudcomb {

// Commands for the manual visible-state core. Like handle_command, expected
// domain errors are returned as {"ok":false,"error":"..."}.
nlohmann::json handle_visible_command(const std::string& command,
                                      const nlohmann::json& request);

} // namespace cloudcomb
