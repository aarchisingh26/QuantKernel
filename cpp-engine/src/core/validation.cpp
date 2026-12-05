#include "quantkernel/core/validation.hpp"

#include <cmath>
#include <string>

namespace qk {

namespace {

std::string format_message(std::string_view context, std::string_view field, std::string_view requirement) {
    std::string message;
    message.append(context).append(": ").append(field).append(" must be ").append(requirement);
    return message;
}

[[noreturn]] void fail(std::string_view context, std::string_view field, std::string_view requirement) {
    raise_validation_error(context, field, requirement);
}

}

ValidationError::ValidationError(std::string_view context, std::string_view field, std::string_view requirement)
    : std::invalid_argument(format_message(context, field, requirement)),
      context_(context),
      field_(field),
      requirement_(requirement) {}

void raise_validation_error(std::string_view context, std::string_view field, std::string_view requirement) {
    throw ValidationError(context, field, requirement);
}

void require_finite(double value, std::string_view context, std::string_view field) {
    if (!std::isfinite(value)) {
        fail(context, field, "finite");
    }
}

void require_positive(double value, std::string_view context, std::string_view field) {
    require_finite(value, context, field);
    if (!(value > 0.0)) {
        fail(context, field, "strictly positive");
    }
}

void require_non_negative(double value, std::string_view context, std::string_view field) {
    require_finite(value, context, field);
    if (value < 0.0) {
        fail(context, field, "non-negative");
    }
}

void validate_option_inputs(const OptionInputs& inputs, std::string_view model, bool allows_foreign_rate) {
    require_positive(inputs.underlying, model, "underlying");
    require_positive(inputs.strike, model, "strike");
    require_non_negative(inputs.volatility, model, "volatility");
    require_non_negative(inputs.time_to_expiry, model, "time_to_expiry");
    require_finite(inputs.domestic_rate, model, "domestic_rate");
    require_finite(inputs.foreign_rate, model, "foreign_rate");
    if (!allows_foreign_rate && inputs.foreign_rate != 0.0) {
        fail(model, "foreign_rate", "zero for this model");
    }
}

}
