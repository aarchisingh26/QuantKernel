#include "quantkernel/models/garman_kohlhagen.hpp"

#include <cmath>

#include "quantkernel/core/validation.hpp"
#include "quantkernel/models/generalized_black.hpp"

namespace qk::garman_kohlhagen {

PricingResult price(const OptionInputs& inputs) {
    validate_option_inputs(inputs, kModelName, true);

    const detail::CarryResult core = detail::generalized_black({
        .type = inputs.type,
        .spot = inputs.underlying,
        .strike = inputs.strike,
        .volatility = inputs.volatility,
        .time = inputs.time_to_expiry,
        .discount_rate = inputs.domestic_rate,
        .carry_yield = inputs.foreign_rate,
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
        .rho_foreign = core.rho_yield,
    };
    return result;
}

double put_call_parity_residual(double call_price, double put_price, const OptionInputs& inputs) {
    const double t = inputs.time_to_expiry;
    const double forward_leg = inputs.underlying * std::exp(-inputs.foreign_rate * t);
    const double strike_leg = inputs.strike * std::exp(-inputs.domestic_rate * t);
    return (call_price - put_price) - (forward_leg - strike_leg);
}

}
