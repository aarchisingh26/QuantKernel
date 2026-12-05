#pragma once

#include <cstdint>
#include <vector>

#include "quantkernel/core/types.hpp"
#include "quantkernel/engine/pricing_engine.hpp"

namespace qk {

struct MonteCarloSettings {
    std::uint64_t paths{100'000};
    std::uint32_t time_steps{1};
    std::uint64_t seed{42};
    double confidence_level{0.95};
};

struct MonteCarloResult {
    double price{0.0};
    double standard_error{0.0};
    double confidence_lower{0.0};
    double confidence_upper{0.0};
    double confidence_level{0.0};
    std::uint64_t observations{0};
    std::uint32_t time_steps{0};
    std::uint64_t seed{0};
    double discount_factor{0.0};
    double elapsed_seconds{0.0};

    [[nodiscard]] constexpr bool contains(double value) const noexcept {
        return confidence_lower <= value && value <= confidence_upper;
    }
};

struct RiskNeutralDynamics {
    double spot{0.0};
    double drift{0.0};
    double volatility{0.0};
    double discount_factor{1.0};
};

class RunningStatistics {
public:
    constexpr void add(double x) noexcept {
        ++count_;
        const double delta = x - mean_;
        mean_ += delta / static_cast<double>(count_);
        m2_ += delta * (x - mean_);
    }

    [[nodiscard]] constexpr std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] constexpr double mean() const noexcept { return mean_; }
    [[nodiscard]] constexpr double m2() const noexcept { return m2_; }
    [[nodiscard]] double sample_variance() const noexcept;

private:
    std::uint64_t count_{0};
    double mean_{0.0};
    double m2_{0.0};
};

[[nodiscard]] RiskNeutralDynamics risk_neutral_dynamics(Model model, const OptionInputs& inputs);

[[nodiscard]] MonteCarloResult monte_carlo_price(Model model, const OptionInputs& inputs,
                                                 const MonteCarloSettings& settings = {});

[[nodiscard]] std::vector<std::vector<double>> simulate_paths(Model model, const OptionInputs& inputs,
                                                              std::uint64_t paths, std::uint32_t time_steps,
                                                              std::uint64_t seed);

}
