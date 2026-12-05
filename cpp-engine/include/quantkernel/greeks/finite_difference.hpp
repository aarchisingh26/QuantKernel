#pragma once

#include <array>
#include <cstdint>
#include <string_view>

#include "quantkernel/core/types.hpp"
#include "quantkernel/engine/pricing_engine.hpp"

namespace qk {

struct BumpSizes {
    double underlying_relative{1.0e-4};
    double volatility{1.0e-4};
    double rate{1.0e-4};
    double time{1.0e-5};
};

enum class DifferenceScheme : std::uint8_t { Central, ForwardOneSided };

struct FiniteDifferenceGreeks {
    Greeks greeks{};
    DifferenceScheme vega_scheme{DifferenceScheme::Central};
    DifferenceScheme theta_scheme{DifferenceScheme::Central};
};

[[nodiscard]] FiniteDifferenceGreeks finite_difference_greeks(const PricingEngine& engine,
                                                              const OptionInputs& inputs,
                                                              const BumpSizes& bumps = {});

struct GreekComparison {
    std::string_view greek;
    double analytical{0.0};
    double numerical{0.0};
    double absolute_error{0.0};
    double relative_error{0.0};
};

[[nodiscard]] std::array<GreekComparison, 6> compare_greeks(const Greeks& analytical, const Greeks& numerical);

}
