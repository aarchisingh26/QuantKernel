#include "quantkernel/montecarlo/monte_carlo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include "quantkernel/core/validation.hpp"
#include "quantkernel/math/normal.hpp"
#include "quantkernel/random/xoshiro256.hpp"

namespace qk {

namespace {

constexpr std::string_view kContext = "monte_carlo";

void validate_settings(const MonteCarloSettings& settings) {
    if (settings.paths < 2) {
        raise_validation_error(kContext, "paths", "at least 2");
    }
    if (settings.time_steps < 1) {
        raise_validation_error(kContext, "time_steps", "at least 1");
    }
    if (std::isnan(settings.confidence_level) || settings.confidence_level <= 0.0 ||
        settings.confidence_level >= 1.0) {
        raise_validation_error(kContext, "confidence_level", "in (0, 1)");
    }
}

struct StepParameters {
    double drift;
    double diffusion;
};

StepParameters step_parameters(const RiskNeutralDynamics& dynamics, double time_to_expiry,
                               std::uint32_t time_steps) {
    const double dt = time_to_expiry / static_cast<double>(time_steps);
    return StepParameters{
        .drift = (dynamics.drift - 0.5 * dynamics.volatility * dynamics.volatility) * dt,
        .diffusion = dynamics.volatility * std::sqrt(dt),
    };
}

}

double RunningStatistics::sample_variance() const noexcept {
    if (count_ < 2) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return m2_ / static_cast<double>(count_ - 1);
}

RiskNeutralDynamics risk_neutral_dynamics(Model model, const OptionInputs& inputs) {
    const auto engine = make_engine(model);
    validate_option_inputs(inputs, engine->name(), engine->uses_foreign_rate());
    return RiskNeutralDynamics{
        .spot = inputs.underlying,
        .drift = inputs.domestic_rate - carry_yield(model, inputs),
        .volatility = inputs.volatility,
        .discount_factor = std::exp(-inputs.domestic_rate * inputs.time_to_expiry),
    };
}

MonteCarloResult monte_carlo_price(Model model, const OptionInputs& inputs, const MonteCarloSettings& settings) {
    validate_settings(settings);
    const RiskNeutralDynamics dynamics = risk_neutral_dynamics(model, inputs);
    const auto started = std::chrono::steady_clock::now();

    const StepParameters step = step_parameters(dynamics, inputs.time_to_expiry, settings.time_steps);
    const double sign = payoff_sign(inputs.type);
    random::Xoshiro256StarStar generator(settings.seed);
    RunningStatistics stats;

    for (std::uint64_t path = 0; path < settings.paths; ++path) {
        double log_return = 0.0;
        for (std::uint32_t s = 0; s < settings.time_steps; ++s) {
            log_return += step.drift + step.diffusion * generator.normal();
        }
        const double terminal = dynamics.spot * std::exp(log_return);
        stats.add(std::max(sign * (terminal - inputs.strike), 0.0));
    }

    const double discount = dynamics.discount_factor;
    const double price = discount * stats.mean();
    const double standard_error = discount * std::sqrt(stats.sample_variance() / static_cast<double>(stats.count()));
    const double z = math::norm_ppf(0.5 + 0.5 * settings.confidence_level);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
    return MonteCarloResult{
        .price = price,
        .standard_error = standard_error,
        .confidence_lower = price - z * standard_error,
        .confidence_upper = price + z * standard_error,
        .confidence_level = settings.confidence_level,
        .observations = stats.count(),
        .time_steps = settings.time_steps,
        .seed = settings.seed,
        .discount_factor = discount,
        .elapsed_seconds = elapsed.count(),
    };
}

std::vector<std::vector<double>> simulate_paths(Model model, const OptionInputs& inputs, std::uint64_t paths,
                                                std::uint32_t time_steps, std::uint64_t seed) {
    if (paths < 1) {
        raise_validation_error(kContext, "paths", "at least 1");
    }
    if (time_steps < 1) {
        raise_validation_error(kContext, "time_steps", "at least 1");
    }
    const RiskNeutralDynamics dynamics = risk_neutral_dynamics(model, inputs);
    const StepParameters step = step_parameters(dynamics, inputs.time_to_expiry, time_steps);
    random::Xoshiro256StarStar generator(seed);
    std::vector<std::vector<double>> out;
    out.reserve(static_cast<std::size_t>(paths));
    for (std::uint64_t p = 0; p < paths; ++p) {
        std::vector<double> path;
        path.reserve(static_cast<std::size_t>(time_steps) + 1U);
        path.push_back(dynamics.spot);
        double log_return = 0.0;
        for (std::uint32_t s = 0; s < time_steps; ++s) {
            log_return += step.drift + step.diffusion * generator.normal();
            path.push_back(dynamics.spot * std::exp(log_return));
        }
        out.push_back(std::move(path));
    }
    return out;
}

}
