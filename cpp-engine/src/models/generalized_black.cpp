#include "quantkernel/models/generalized_black.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "quantkernel/math/normal.hpp"

namespace qk::detail {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

double degenerate_d(double log_moneyness) noexcept {
    if (log_moneyness > 0.0) {
        return kInfinity;
    }
    if (log_moneyness < 0.0) {
        return -kInfinity;
    }
    return 0.0;
}

}

CarryResult generalized_black(const CarryInputs& in) noexcept {
    const double s = in.spot;
    const double k = in.strike;
    const double sigma = in.volatility;
    const double t = in.time;
    const double r = in.discount_rate;
    const double q = in.carry_yield;

    const double df_r = std::exp(-r * t);
    const double df_q = std::exp(-q * t);
    const double sqrt_t = std::sqrt(t);
    const double stddev = sigma * sqrt_t;
    const double log_moneyness = std::log(s / k) + (r - q) * t;

    double d1 = 0.0;
    double d2 = 0.0;
    if (stddev > 0.0) {
        d1 = log_moneyness / stddev + 0.5 * stddev;
        d2 = d1 - stddev;
    } else {
        d1 = degenerate_d(log_moneyness);
        d2 = d1;
    }

    const double omega = payoff_sign(in.type);
    const double n_d1 = math::norm_cdf(omega * d1);
    const double n_d2 = math::norm_cdf(omega * d2);
    const double pdf_d1 = math::norm_pdf(d1);

    const double discounted_spot = s * df_q;
    const double discounted_strike = k * df_r;

    CarryResult out;
    out.price = omega * (discounted_spot * n_d1 - discounted_strike * n_d2);
    out.delta = omega * df_q * n_d1;
    out.vega = discounted_spot * pdf_d1 * sqrt_t;

    double volatility_decay = 0.0;
    if (stddev > 0.0) {
        out.gamma = df_q * pdf_d1 / (s * stddev);
        volatility_decay = discounted_spot * pdf_d1 * sigma / (2.0 * sqrt_t);
    } else {
        const bool at_the_money = log_moneyness == 0.0;
        out.gamma = at_the_money ? kInfinity : 0.0;
        volatility_decay = (at_the_money && t == 0.0 && sigma > 0.0) ? kInfinity : 0.0;
    }

    out.theta = -volatility_decay + omega * (q * discounted_spot * n_d1 - r * discounted_strike * n_d2);
    out.rho_discount = omega * t * discounted_strike * n_d2;
    out.rho_yield = -omega * t * discounted_spot * n_d1;
    return out;
}

double intrinsic_value(OptionType type, double underlying, double strike) noexcept {
    return std::max(payoff_sign(type) * (underlying - strike), 0.0);
}

}
