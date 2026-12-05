#pragma once

#include "quantkernel/core/types.hpp"

namespace qk::black_scholes {

inline constexpr std::string_view kModelName = "Black-Scholes";

PricingResult price(const OptionInputs& inputs);

double put_call_parity_residual(double call_price, double put_price, const OptionInputs& inputs);

}
