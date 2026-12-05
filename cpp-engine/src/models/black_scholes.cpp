#include "quantkernel/models/black_scholes.hpp"

#include <cmath>

#include "quantkernel/core/validation.hpp"
#include "quantkernel/models/generalized_black.hpp"

namespace qk::black_scholes {

PricingResult price(const OptionInputs& inputs) {
    validate_option_inputs(inputs, kModelName, false);

    const detail::CarryResult core = detail::generalized_black({
        .type = inputs.type,
        .spot = inputs.underlying,
        .strike = inputs.strike,
        .volatility = inputs.volatility,
        .time = inputs.time_to_expiry,
        .discount_rate = inputs.domestic_rate,
        .carry_yield = 0.0,
    });

    PricingResult result;
    result.price = core.price;
    result.intrinsic_value = detail::intrinsic_value(inputs.type, inputs.underlying, inputs.strike);
    result.time_value = result.price - result.intrinsic_value;
    result.greeks = Greeks{
        .delta = core.delta,
        .gamma = core.gamma,
        .vega = core.vega,
        .theta = core.theta,
        .rho_domestic = core.rho_discount,
        .rho_foreign = 0.0,
    };
    return result;
}

double put_call_parity_residual(double call_price, double put_price, const OptionInputs& inputs) {
    const double discounted_strike = inputs.strike * std::exp(-inputs.domestic_rate * inputs.time_to_expiry);
    return (call_price - put_price) - (inputs.underlying - discounted_strike);
}

}
