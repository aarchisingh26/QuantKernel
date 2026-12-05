#include "quantkernel/greeks/finite_difference.hpp"

#include <algorithm>
#include <cmath>

#include "quantkernel/core/validation.hpp"

namespace qk {

namespace {

void validate_bumps(const BumpSizes& bumps) {
    if (bumps.underlying_relative <= 0.0 || bumps.underlying_relative >= 1.0 || std::isnan(bumps.underlying_relative)) {
        raise_validation_error("finite_difference_greeks", "underlying_relative", "in (0, 1)");
    }
    if (!(bumps.volatility > 0.0) || !(bumps.rate > 0.0) || !(bumps.time > 0.0)) {
        raise_validation_error("finite_difference_greeks", "bump sizes", "strictly positive");
    }
}

struct Derivative {
    double value{0.0};
    DifferenceScheme scheme{DifferenceScheme::Central};
};

template <class Pricer>
Derivative first_derivative(const Pricer& value_at, double x, double h, bool central_allowed) {
    if (central_allowed) {
        return {.value = (value_at(x + h) - value_at(x - h)) / (2.0 * h), .scheme = DifferenceScheme::Central};
    }
    const double f0 = value_at(x);
    const double f1 = value_at(x + h);
    const double f2 = value_at(x + 2.0 * h);
    return {.value = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h), .scheme = DifferenceScheme::ForwardOneSided};
}

}

FiniteDifferenceGreeks finite_difference_greeks(const PricingEngine& engine, const OptionInputs& inputs,
                                                const BumpSizes& bumps) {
    validate_bumps(bumps);

    auto value_with = [&engine, &inputs](auto mutate) {
        OptionInputs bumped = inputs;
        mutate(bumped);
        return engine.price(bumped).price;
    };

    const double base_value = engine.price(inputs).price;

    const double h_s = bumps.underlying_relative * inputs.underlying;
    const auto spot_value = [&](double s) { return value_with([s](OptionInputs& x) { x.underlying = s; }); };
    const double up = spot_value(inputs.underlying + h_s);
    const double down = spot_value(inputs.underlying - h_s);

    const auto vol_value = [&](double v) { return value_with([v](OptionInputs& x) { x.volatility = v; }); };
    const Derivative vega =
        first_derivative(vol_value, inputs.volatility, bumps.volatility, inputs.volatility - bumps.volatility >= 0.0);

    const auto time_value = [&](double t) { return value_with([t](OptionInputs& x) { x.time_to_expiry = t; }); };
    const Derivative d_value_d_expiry =
        first_derivative(time_value, inputs.time_to_expiry, bumps.time, inputs.time_to_expiry - bumps.time >= 0.0);

    const auto domestic_value = [&](double r) { return value_with([r](OptionInputs& x) { x.domestic_rate = r; }); };
    const Derivative rho_d = first_derivative(domestic_value, inputs.domestic_rate, bumps.rate, true);

    double rho_f = 0.0;
    if (engine.uses_foreign_rate()) {
        const auto foreign_value = [&](double r) { return value_with([r](OptionInputs& x) { x.foreign_rate = r; }); };
        rho_f = first_derivative(foreign_value, inputs.foreign_rate, bumps.rate, true).value;
    }

    FiniteDifferenceGreeks out;
    out.greeks.delta = (up - down) / (2.0 * h_s);
    out.greeks.gamma = (up - 2.0 * base_value + down) / (h_s * h_s);
    out.greeks.vega = vega.value;
    out.greeks.theta = -d_value_d_expiry.value;
    out.greeks.rho_domestic = rho_d.value;
    out.greeks.rho_foreign = rho_f;
    out.vega_scheme = vega.scheme;
    out.theta_scheme = d_value_d_expiry.scheme;
    return out;
}

std::array<GreekComparison, 6> compare_greeks(const Greeks& analytical, const Greeks& numerical) {
    auto row = [](std::string_view name, double a, double n) {
        const double abs_err = std::abs(a - n);
        const double scale = std::max(std::abs(a), std::abs(n));
        return GreekComparison{
            .greek = name,
            .analytical = a,
            .numerical = n,
            .absolute_error = abs_err,
            .relative_error = scale > 0.0 ? abs_err / scale : 0.0,
        };
    };
    return {
        row("delta", analytical.delta, numerical.delta),
        row("gamma", analytical.gamma, numerical.gamma),
        row("vega", analytical.vega, numerical.vega),
        row("theta", analytical.theta, numerical.theta),
        row("rho_domestic", analytical.rho_domestic, numerical.rho_domestic),
        row("rho_foreign", analytical.rho_foreign, numerical.rho_foreign),
    };
}

}
