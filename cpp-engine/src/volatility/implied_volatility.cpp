#include "quantkernel/volatility/implied_volatility.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "quantkernel/core/validation.hpp"

namespace qk {

namespace {

constexpr std::string_view kContext = "implied_volatility";

void validate_settings(const SolverSettings& settings) {
    require_positive(settings.volatility_tolerance, kContext, "volatility_tolerance");
    require_positive(settings.price_tolerance, kContext, "price_tolerance");
    require_positive(settings.min_volatility, kContext, "min_volatility");
    require_positive(settings.max_volatility_uncertainty, kContext, "max_volatility_uncertainty");
    require_finite(settings.max_volatility, kContext, "max_volatility");
    if (!(settings.max_volatility > settings.min_volatility)) {
        raise_validation_error(kContext, "max_volatility", "greater than min_volatility");
    }
    if (settings.max_iterations < 1) {
        raise_validation_error(kContext, "max_iterations", "at least 1");
    }
}

std::string error_message(const ImpliedVolatilityResult& result) {
    std::string message(kContext);
    message.append(": ").append(to_string(result.status)).append(" (").append(to_string(result.method)).append(")");
    return message;
}

double initial_guess_from_inflection(Model model, const OptionInputs& inputs, double low, double high) {
    const double t = inputs.time_to_expiry;
    const double forward = inputs.underlying * std::exp((inputs.domestic_rate - carry_yield(model, inputs)) * t);
    double guess = std::sqrt(2.0 * std::abs(std::log(forward / inputs.strike)) / t);
    if (guess == 0.0) {
        guess = 0.2;
    }
    return std::clamp(guess, low, high);
}

class Solver {
public:
    Solver(const PricingEngine& engine, double target, const OptionInputs& base, SolverMethod method,
           const SolverSettings& settings, PriceBounds bounds, double tolerance)
        : engine_(&engine),
          target_(target),
          base_(base),
          method_(method),
          settings_(settings),
          bounds_(bounds),
          tolerance_(tolerance) {}

    [[nodiscard]] PricingResult price_at(double sigma) const {
        OptionInputs inputs = base_;
        inputs.volatility = sigma;
        return engine_->price(inputs);
    }

    [[nodiscard]] ImpliedVolatilityResult outcome(ImpliedVolatilityStatus status, double sigma, int iterations,
                                                  int fallbacks) const {
        ImpliedVolatilityResult result{
            .status = status,
            .method = method_,
            .volatility = sigma,
            .iterations = iterations,
            .bisection_steps = fallbacks,
            .price_error = std::numeric_limits<double>::quiet_NaN(),
            .vega = std::numeric_limits<double>::quiet_NaN(),
            .bounds = bounds_,
        };
        if (std::isfinite(sigma)) {
            const PricingResult priced = price_at(sigma);
            result.price_error = priced.price - target_;
            result.vega = priced.greeks.vega;
        }
        return result;
    }

    [[nodiscard]] ImpliedVolatilityResult failure(ImpliedVolatilityStatus status) const {
        return outcome(status, std::numeric_limits<double>::quiet_NaN(), 0, 0);
    }

    [[nodiscard]] ImpliedVolatilityResult finish(double sigma, int iterations, int fallbacks) const {
        const double vega = price_at(sigma).greeks.vega;
        const bool identifiable = vega > 0.0 && tolerance_ / vega <= settings_.max_volatility_uncertainty;
        return outcome(identifiable ? ImpliedVolatilityStatus::Converged : ImpliedVolatilityStatus::NotIdentifiable,
                       sigma, iterations, fallbacks);
    }

    [[nodiscard]] ImpliedVolatilityResult iterate(double sigma) const {
        double low = settings_.min_volatility;
        double high = settings_.max_volatility;
        int fallbacks = 0;
        for (int iteration = 1; iteration <= settings_.max_iterations; ++iteration) {
            const PricingResult priced = price_at(sigma);
            const double error = priced.price - target_;
            if (std::abs(error) <= tolerance_) {
                return finish(sigma, iteration, fallbacks);
            }
            if (error > 0.0) {
                high = sigma;
            } else {
                low = sigma;
            }
            if (high - low <= settings_.volatility_tolerance) {
                return finish(0.5 * (low + high), iteration, fallbacks);
            }
            double candidate = std::numeric_limits<double>::quiet_NaN();
            if (method_ == SolverMethod::Newton && priced.greeks.vega > 0.0) {
                candidate = sigma - error / priced.greeks.vega;
            }
            if (std::isnan(candidate) || candidate <= low || candidate >= high) {
                candidate = 0.5 * (low + high);
                if (method_ == SolverMethod::Newton) {
                    ++fallbacks;
                }
            }
            if (std::abs(candidate - sigma) <= settings_.volatility_tolerance) {
                return finish(candidate, iteration, fallbacks);
            }
            sigma = candidate;
        }
        return outcome(ImpliedVolatilityStatus::MaxIterations, sigma, settings_.max_iterations, fallbacks);
    }

private:
    const PricingEngine* engine_;
    double target_;
    OptionInputs base_;
    SolverMethod method_;
    SolverSettings settings_;
    PriceBounds bounds_;
    double tolerance_;
};

}

std::string_view to_string(SolverMethod method) noexcept {
    switch (method) {
        case SolverMethod::Bisection:
            return "bisection";
        case SolverMethod::Newton:
            return "newton";
    }
    return "unknown";
}

std::string_view to_string(ImpliedVolatilityStatus status) noexcept {
    switch (status) {
        case ImpliedVolatilityStatus::Converged:
            return "converged";
        case ImpliedVolatilityStatus::BelowLowerBound:
            return "below_lower_bound";
        case ImpliedVolatilityStatus::AboveUpperBound:
            return "above_upper_bound";
        case ImpliedVolatilityStatus::NotIdentifiable:
            return "not_identifiable";
        case ImpliedVolatilityStatus::OutsideSearchRange:
            return "outside_search_range";
        case ImpliedVolatilityStatus::MaxIterations:
            return "max_iterations";
    }
    return "unknown";
}

double ImpliedVolatilityResult::value() const {
    if (!converged()) {
        throw ImpliedVolatilityError(*this);
    }
    return volatility;
}

ImpliedVolatilityError::ImpliedVolatilityError(const ImpliedVolatilityResult& result)
    : std::runtime_error(error_message(result)), result_(result) {}

double carry_yield(Model model, const OptionInputs& inputs) noexcept {
    switch (model) {
        case Model::BlackScholes:
            return 0.0;
        case Model::GarmanKohlhagen:
            return inputs.foreign_rate;
        case Model::Black76:
            return inputs.domestic_rate;
    }
    return 0.0;
}

PriceBounds no_arbitrage_bounds(Model model, const OptionInputs& inputs) {
    const double t = inputs.time_to_expiry;
    const double underlying_pv = inputs.underlying * std::exp(-carry_yield(model, inputs) * t);
    const double strike_pv = inputs.strike * std::exp(-inputs.domestic_rate * t);
    if (inputs.type == OptionType::Call) {
        return PriceBounds{.lower = std::max(underlying_pv - strike_pv, 0.0), .upper = underlying_pv};
    }
    return PriceBounds{.lower = std::max(strike_pv - underlying_pv, 0.0), .upper = strike_pv};
}

ImpliedVolatilityResult implied_volatility(const PricingEngine& engine, double target_price,
                                           const OptionInputs& inputs, SolverMethod method,
                                           const SolverSettings& settings, std::optional<double> initial_guess) {
    validate_settings(settings);
    OptionInputs base = inputs;
    base.volatility = 0.0;
    (void)engine.price(base);
    require_finite(target_price, kContext, "target_price");
    if (initial_guess) {
        require_finite(*initial_guess, kContext, "initial_guess");
    }

    const PriceBounds bounds = no_arbitrage_bounds(engine.model(), base);
    const double tolerance =
        std::max(settings.price_tolerance, 16.0 * std::numeric_limits<double>::epsilon() * base.underlying);
    const Solver solver(engine, target_price, base, method, settings, bounds, tolerance);

    if (target_price < bounds.lower - tolerance) {
        return solver.failure(ImpliedVolatilityStatus::BelowLowerBound);
    }
    if (target_price > bounds.upper + tolerance) {
        return solver.failure(ImpliedVolatilityStatus::AboveUpperBound);
    }
    if (base.time_to_expiry == 0.0 || target_price <= bounds.lower + tolerance ||
        target_price >= bounds.upper - tolerance) {
        return solver.failure(ImpliedVolatilityStatus::NotIdentifiable);
    }

    const double low = settings.min_volatility;
    const double high = settings.max_volatility;
    if (solver.price_at(low).price - target_price > tolerance ||
        solver.price_at(high).price - target_price < -tolerance) {
        return solver.failure(ImpliedVolatilityStatus::OutsideSearchRange);
    }

    double start = 0.5 * (low + high);
    if (method == SolverMethod::Newton) {
        start = initial_guess ? std::clamp(*initial_guess, low, high)
                              : initial_guess_from_inflection(engine.model(), base, low, high);
    }
    return solver.iterate(start);
}

}
