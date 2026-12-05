#pragma once

#include "quantkernel/core/types.hpp"

namespace qk {

inline constexpr double kCalendarDaysPerYear = 365.0;
inline constexpr double kVolatilityPoint = 0.01;
inline constexpr double kBasisPoint = 1.0e-4;

struct ReportedGreeks {
    double delta{0.0};
    double gamma{0.0};
    double vega_per_vol_point{0.0};
    double theta_per_calendar_day{0.0};
    double rho_domestic_per_bp{0.0};
    double rho_foreign_per_bp{0.0};
};

constexpr ReportedGreeks to_reporting_units(const Greeks& g) noexcept {
    return ReportedGreeks{
        .delta = g.delta,
        .gamma = g.gamma,
        .vega_per_vol_point = g.vega * kVolatilityPoint,
        .theta_per_calendar_day = g.theta / kCalendarDaysPerYear,
        .rho_domestic_per_bp = g.rho_domestic * kBasisPoint,
        .rho_foreign_per_bp = g.rho_foreign * kBasisPoint,
    };
}

struct PositionValuation {
    double units{0.0};
    double unit_price{0.0};
    double total_value{0.0};
    Greeks greeks{};
};

constexpr PositionValuation scale_to_position(const PricingResult& result, double signed_quantity,
                                              double contract_multiplier) noexcept {
    const double units = signed_quantity * contract_multiplier;
    const Greeks& g = result.greeks;
    return PositionValuation{
        .units = units,
        .unit_price = result.price,
        .total_value = result.price * units,
        .greeks = Greeks{
            .delta = g.delta * units,
            .gamma = g.gamma * units,
            .vega = g.vega * units,
            .theta = g.theta * units,
            .rho_domestic = g.rho_domestic * units,
            .rho_foreign = g.rho_foreign * units,
        },
    };
}

}
