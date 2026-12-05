#pragma once

#include <cstdint>
#include <string_view>

namespace qk {

enum class OptionType : std::uint8_t { Call, Put };

constexpr std::string_view to_string(OptionType type) noexcept {
    return type == OptionType::Call ? "call" : "put";
}

constexpr double payoff_sign(OptionType type) noexcept {
    return type == OptionType::Call ? 1.0 : -1.0;
}

struct OptionInputs {
    OptionType type{OptionType::Call};
    double underlying{0.0};
    double strike{0.0};
    double volatility{0.0};
    double time_to_expiry{0.0};
    double domestic_rate{0.0};
    double foreign_rate{0.0};
};

struct Greeks {
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double theta{0.0};
    double rho_domestic{0.0};
    double rho_foreign{0.0};
};

struct PricingResult {
    double price{0.0};
    double intrinsic_value{0.0};
    double time_value{0.0};
    Greeks greeks{};
};

}
