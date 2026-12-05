#pragma once

#include "quantkernel/core/types.hpp"

namespace qk::garman_kohlhagen {

inline constexpr std::string_view kModelName = "Garman-Kohlhagen";

PricingResult price(const OptionInputs& inputs);

double put_call_parity_residual(double call_price, double put_price, const OptionInputs& inputs);

}
