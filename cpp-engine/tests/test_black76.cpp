#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "quantkernel/core/conventions.hpp"
#include "quantkernel/models/black76.hpp"
#include "quantkernel/models/black_scholes.hpp"
#include "test_support.hpp"

using qk::OptionInputs;
using qk::OptionType;
namespace b76 = qk::black76;

namespace {

OptionInputs hull_futures_put() {
    return OptionInputs{
        .type = OptionType::Put,
        .underlying = 20.0,
        .strike = 20.0,
        .volatility = 0.25,
        .time_to_expiry = 4.0 / 12.0,
        .domestic_rate = 0.09,
    };
}

}

TEST(Black76, MatchesHullFuturesOptionExample) {
    EXPECT_NEAR(b76::price(hull_futures_put()).price, 1.1166, 5e-5);
}

TEST(Black76, EqualsBlackScholesOnDiscountedForward) {
    for (const OptionInputs& in : qk::test::scenario_grid(qk::Model::Black76)) {
        OptionInputs spot_equivalent = in;
        spot_equivalent.underlying = in.underlying * std::exp(-in.domestic_rate * in.time_to_expiry);
        const double expected = qk::black_scholes::price(spot_equivalent).price;
        EXPECT_NEAR(b76::price(in).price, expected, 1e-12 * in.underlying);
    }
}

TEST(Black76, PutCallParityHoldsAcrossGrid) {
    for (const OptionInputs& in : qk::test::scenario_grid(qk::Model::Black76)) {
        const double call = b76::price(qk::test::with_type(in, OptionType::Call)).price;
        const double put = b76::price(qk::test::with_type(in, OptionType::Put)).price;
        EXPECT_NEAR(b76::put_call_parity_residual(call, put, in), 0.0, 1e-12 * in.underlying);
    }
}

TEST(Black76, RhoEqualsMinusTimeTimesValue) {
    for (const OptionInputs& in : qk::test::scenario_grid(qk::Model::Black76)) {
        const qk::PricingResult r = b76::price(in);
        EXPECT_NEAR(r.greeks.rho_domestic, -in.time_to_expiry * r.price, 1e-11 * in.underlying);
        EXPECT_DOUBLE_EQ(r.greeks.rho_foreign, 0.0);
    }
}

TEST(Black76, AtTheMoneyCallAndPutHaveEqualValue) {
    const OptionInputs put = hull_futures_put();
    const OptionInputs call = qk::test::with_type(put, OptionType::Call);
    EXPECT_NEAR(b76::price(call).price, b76::price(put).price, 1e-14);
}

TEST(Black76, ZeroVolatilityAndZeroExpiry) {
    OptionInputs in = hull_futures_put();
    in.type = OptionType::Call;
    in.underlying = 25.0;
    in.volatility = 0.0;
    EXPECT_NEAR(b76::price(in).price, 5.0 * std::exp(-0.09 / 3.0), 1e-14);

    in.volatility = 0.25;
    in.time_to_expiry = 0.0;
    EXPECT_DOUBLE_EQ(b76::price(in).price, 5.0);
}

TEST(Black76, WtiPositionUsesContractMultiplier) {
    const OptionInputs in{
        .type = OptionType::Call,
        .underlying = 72.5,
        .strike = 75.0,
        .volatility = 0.35,
        .time_to_expiry = 0.5,
        .domestic_rate = 0.045,
    };
    const qk::PricingResult unit = b76::price(in);
    const qk::PositionValuation position = qk::scale_to_position(unit, 10.0, 1000.0);
    EXPECT_DOUBLE_EQ(position.units, 10000.0);
    EXPECT_DOUBLE_EQ(position.total_value, unit.price * 10000.0);
}

TEST(Black76, RejectsNonPositiveFuturesPrices) {
    OptionInputs in = hull_futures_put();
    in.underlying = 0.0;
    EXPECT_THROW((void)b76::price(in), std::invalid_argument);
    in.underlying = -37.63;
    EXPECT_THROW((void)b76::price(in), std::invalid_argument);
    in.underlying = 20.0;
    in.strike = -5.0;
    EXPECT_THROW((void)b76::price(in), std::invalid_argument);
    in.strike = 20.0;
    in.foreign_rate = 0.01;
    EXPECT_THROW((void)b76::price(in), std::invalid_argument);
}
