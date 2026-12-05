#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "quantkernel/core/types.hpp"
#include "quantkernel/engine/pricing_engine.hpp"

namespace qk {

enum class SolverMethod : std::uint8_t { Bisection, Newton };

enum class ImpliedVolatilityStatus : std::uint8_t {
    Converged,
    BelowLowerBound,
    AboveUpperBound,
    NotIdentifiable,
    OutsideSearchRange,
    MaxIterations,
};

[[nodiscard]] std::string_view to_string(SolverMethod method) noexcept;

[[nodiscard]] std::string_view to_string(ImpliedVolatilityStatus status) noexcept;

struct SolverSettings {
    double volatility_tolerance{1e-12};
    double price_tolerance{1e-12};
    int max_iterations{200};
    double min_volatility{1e-9};
    double max_volatility{10.0};
    double max_volatility_uncertainty{1e-8};
};

struct PriceBounds {
    double lower{0.0};
    double upper{0.0};
};

struct ImpliedVolatilityResult {
    ImpliedVolatilityStatus status{ImpliedVolatilityStatus::MaxIterations};
    SolverMethod method{SolverMethod::Newton};
    double volatility{0.0};
    int iterations{0};
    int bisection_steps{0};
    double price_error{0.0};
    double vega{0.0};
    PriceBounds bounds{};

    [[nodiscard]] bool converged() const noexcept { return status == ImpliedVolatilityStatus::Converged; }

    [[nodiscard]] double value() const;
};

class ImpliedVolatilityError : public std::runtime_error {
public:
    explicit ImpliedVolatilityError(const ImpliedVolatilityResult& result);

    [[nodiscard]] const ImpliedVolatilityResult& result() const noexcept { return result_; }

private:
    ImpliedVolatilityResult result_;
};

[[nodiscard]] double carry_yield(Model model, const OptionInputs& inputs) noexcept;

[[nodiscard]] PriceBounds no_arbitrage_bounds(Model model, const OptionInputs& inputs);

[[nodiscard]] ImpliedVolatilityResult implied_volatility(const PricingEngine& engine, double target_price,
                                                         const OptionInputs& inputs,
                                                         SolverMethod method = SolverMethod::Newton,
                                                         const SolverSettings& settings = {},
                                                         std::optional<double> initial_guess = std::nullopt);

}
