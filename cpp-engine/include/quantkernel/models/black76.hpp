#pragma once

#include "quantkernel/core/types.hpp"

namespace qk::black76 {

inline constexpr std::string_view kModelName = "Black-76";

PricingResult price(const OptionInputs& inputs);

double put_call_parity_residual(double call_price, double put_price, const OptionInputs& inputs);

}
