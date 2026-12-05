#pragma once

#include "quantkernel/core/types.hpp"

namespace qk::detail {

struct CarryInputs {
    OptionType type{OptionType::Call};
    double spot{0.0};
    double strike{0.0};
    double volatility{0.0};
    double time{0.0};
    double discount_rate{0.0};
    double carry_yield{0.0};
};

struct CarryResult {
    double price{0.0};
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double theta{0.0};
    double rho_discount{0.0};
    double rho_yield{0.0};
};

CarryResult generalized_black(const CarryInputs& inputs) noexcept;

double intrinsic_value(OptionType type, double underlying, double strike) noexcept;

}
