#include "quantkernel/models/fx_forward.hpp"

#include <cmath>
#include <string_view>

#include "quantkernel/core/validation.hpp"

namespace qk::fx_forward {

namespace {

constexpr std::string_view kContext = "FX forward";

void validate(const ForwardInputs& inputs) {
    require_positive(inputs.spot, kContext, "spot");
    require_finite(inputs.domestic_rate, kContext, "domestic_rate");
    require_finite(inputs.foreign_rate, kContext, "foreign_rate");
    require_non_negative(inputs.time_to_maturity, kContext, "time_to_maturity");
}

}

double forward_rate(const ForwardInputs& inputs) {
    validate(inputs);
    return inputs.spot * std::exp((inputs.domestic_rate - inputs.foreign_rate) * inputs.time_to_maturity);
}

double long_forward_present_value(const ForwardInputs& inputs, double contracted_rate, double foreign_notional) {
    validate(inputs);
    require_positive(contracted_rate, kContext, "contracted_rate");
    require_finite(foreign_notional, kContext, "foreign_notional");
    const double domestic_discount = std::exp(-inputs.domestic_rate * inputs.time_to_maturity);
    return foreign_notional * (forward_rate(inputs) - contracted_rate) * domestic_discount;
}

}
