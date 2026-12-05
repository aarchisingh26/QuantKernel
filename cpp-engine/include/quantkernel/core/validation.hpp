#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

#include "quantkernel/core/types.hpp"

namespace qk {

class ValidationError : public std::invalid_argument {
public:
    ValidationError(std::string_view context, std::string_view field, std::string_view requirement);

    [[nodiscard]] const std::string& context() const noexcept { return context_; }
    [[nodiscard]] const std::string& field() const noexcept { return field_; }
    [[nodiscard]] const std::string& requirement() const noexcept { return requirement_; }

private:
    std::string context_;
    std::string field_;
    std::string requirement_;
};

[[noreturn]] void raise_validation_error(std::string_view context, std::string_view field,
                                         std::string_view requirement);

void require_finite(double value, std::string_view context, std::string_view field);

void require_positive(double value, std::string_view context, std::string_view field);

void require_non_negative(double value, std::string_view context, std::string_view field);

void validate_option_inputs(const OptionInputs& inputs, std::string_view model, bool allows_foreign_rate);

}
