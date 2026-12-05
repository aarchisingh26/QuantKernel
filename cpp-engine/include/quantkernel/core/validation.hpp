#pragma once

#include <string_view>

#include "quantkernel/core/types.hpp"

namespace qk {

void require_finite(double value, std::string_view context, std::string_view field);

void require_positive(double value, std::string_view context, std::string_view field);

void require_non_negative(double value, std::string_view context, std::string_view field);

void validate_option_inputs(const OptionInputs& inputs, std::string_view model, bool allows_foreign_rate);

}
