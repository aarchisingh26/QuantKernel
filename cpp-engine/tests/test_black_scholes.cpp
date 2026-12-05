#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "quantkernel/models/black_scholes.hpp"
#include "test_support.hpp"

using qk::OptionInputs;
using qk::OptionType;
namespace bs = qk::black_scholes;

namespace {

OptionInputs hull_example(OptionType type) {
    return OptionInputs{
        .type = type,
        .underlying = 42.0,
        .strike = 40.0,
        .volatility = 0.2,
        .time_to_expiry = 0.5,
        .domestic_rate = 0.1,
    };
}

}

TEST(BlackScholes, MatchesHullTextbookExample) {
    EXPECT_NEAR(bs::price(hull_example(OptionType::Call)).price, 4.7594, 5e-5);
    EXPECT_NEAR(bs::price(hull_example(OptionType::Put)).price, 0.8086, 5e-5);
}

TEST(BlackScholes, PutCallParityHoldsAcrossGrid) {
    for (const OptionInputs& in : qk::test::scenario_grid(qk::Model::BlackScholes)) {
        const double call = bs::price(qk::test::with_type(in, OptionType::Call)).price;
        const double put = bs::price(qk::test::with_type(in, OptionType::Put)).price;
        EXPECT_NEAR(bs::put_call_parity_residual(call, put, in), 0.0, 1e-11 * in.underlying);
    }
}

TEST(BlackScholes, PricesRespectNoArbitrageBounds) {
    for (const OptionInputs& in : qk::test::scenario_grid(qk::Model::BlackScholes)) {
        const double pv_strike = in.strike * std::exp(-in.domestic_rate * in.time_to_expiry);
        const double price = bs::price(in).price;
        const double tol = 1e-12 * in.underlying;
        if (in.type == OptionType::Call) {
            EXPECT_GE(price, std::max(in.underlying - pv_strike, 0.0) - tol);
            EXPECT_LE(price, in.underlying + tol);
        } else {
            EXPECT_GE(price, std::max(pv_strike - in.underlying, 0.0) - tol);
            EXPECT_LE(price, pv_strike + tol);
        }
    }
}

TEST(BlackScholes, ZeroVolatilityGivesDiscountedForwardIntrinsic) {
    OptionInputs in = hull_example(OptionType::Call);
    in.volatility = 0.0;
    const double pv_strike = in.strike * std::exp(-in.domestic_rate * in.time_to_expiry);
    EXPECT_NEAR(bs::price(in).price, in.underlying - pv_strike, 1e-12);
    EXPECT_DOUBLE_EQ(bs::price(in).greeks.delta, 1.0);
    EXPECT_DOUBLE_EQ(bs::price(in).greeks.gamma, 0.0);

    in.type = OptionType::Put;
    EXPECT_DOUBLE_EQ(bs::price(in).price, 0.0);
    EXPECT_DOUBLE_EQ(bs::price(in).greeks.delta, 0.0);
}

TEST(BlackScholes, ZeroTimeToExpiryGivesIntrinsicValue) {
    OptionInputs in = hull_example(OptionType::Call);
    in.time_to_expiry = 0.0;
    const qk::PricingResult call = bs::price(in);
    EXPECT_DOUBLE_EQ(call.price, 2.0);
    EXPECT_DOUBLE_EQ(call.intrinsic_value, 2.0);
    EXPECT_DOUBLE_EQ(call.time_value, 0.0);
    EXPECT_DOUBLE_EQ(call.greeks.delta, 1.0);
    EXPECT_DOUBLE_EQ(call.greeks.vega, 0.0);

    in.type = OptionType::Put;
    EXPECT_DOUBLE_EQ(bs::price(in).price, 0.0);

    in.strike = in.underlying;
    EXPECT_DOUBLE_EQ(bs::price(in).price, 0.0);
    EXPECT_DOUBLE_EQ(bs::price(in).greeks.delta, -0.5);
}

TEST(BlackScholes, DeepInTheMoneyCallApproachesForwardValue) {
    OptionInputs in = hull_example(OptionType::Call);
    in.strike = 1.0;
    const qk::PricingResult result = bs::price(in);
    const double pv_strike = in.strike * std::exp(-in.domestic_rate * in.time_to_expiry);
    EXPECT_NEAR(result.price, in.underlying - pv_strike, 1e-12);
    EXPECT_NEAR(result.greeks.delta, 1.0, 1e-12);
    EXPECT_NEAR(result.greeks.gamma, 0.0, 1e-12);
}

TEST(BlackScholes, DeepOutOfTheMoneyCallIsWorthlessButNonNegative) {
    OptionInputs in = hull_example(OptionType::Call);
    in.strike = 1000.0;
    const qk::PricingResult result = bs::price(in);
    EXPECT_GE(result.price, 0.0);
    EXPECT_LT(result.price, 1e-12);
    EXPECT_GE(result.greeks.delta, 0.0);
    EXPECT_LT(result.greeks.delta, 1e-12);
}

TEST(BlackScholes, NegativeRatesProduceValidPrices) {
    OptionInputs in = hull_example(OptionType::Call);
    in.domestic_rate = -0.0075;
    const double call = bs::price(in).price;
    const double put = bs::price(qk::test::with_type(in, OptionType::Put)).price;
    EXPECT_GT(call, 0.0);
    EXPECT_GT(put, 0.0);
    EXPECT_NEAR(bs::put_call_parity_residual(call, put, in), 0.0, 1e-12);
    EXPECT_LT(bs::price(in).greeks.theta, 0.0);
}

TEST(BlackScholes, TimeValueIsPriceMinusIntrinsic) {
    const qk::PricingResult result = bs::price(hull_example(OptionType::Call));
    EXPECT_DOUBLE_EQ(result.intrinsic_value, 2.0);
    EXPECT_DOUBLE_EQ(result.time_value, result.price - 2.0);
    EXPECT_GT(result.time_value, 0.0);
}

TEST(BlackScholes, RejectsInvalidInputs) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const OptionInputs base = hull_example(OptionType::Call);

    auto expect_throw = [&](auto mutate) {
        OptionInputs in = base;
        mutate(in);
        EXPECT_THROW((void)bs::price(in), std::invalid_argument);
    };
    expect_throw([](OptionInputs& in) { in.underlying = 0.0; });
    expect_throw([](OptionInputs& in) { in.underlying = -42.0; });
    expect_throw([](OptionInputs& in) { in.strike = 0.0; });
    expect_throw([](OptionInputs& in) { in.volatility = -0.01; });
    expect_throw([](OptionInputs& in) { in.time_to_expiry = -0.1; });
    expect_throw([nan](OptionInputs& in) { in.volatility = nan; });
    expect_throw([inf](OptionInputs& in) { in.domestic_rate = inf; });
    expect_throw([](OptionInputs& in) { in.foreign_rate = 0.01; });
}
