#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "quantkernel/core/conventions.hpp"
#include "quantkernel/models/black_scholes.hpp"
#include "quantkernel/models/fx_forward.hpp"
#include "quantkernel/models/garman_kohlhagen.hpp"
#include "test_support.hpp"

using qk::OptionInputs;
using qk::OptionType;
namespace gk = qk::garman_kohlhagen;

namespace {

OptionInputs usdcad_call() {
    return OptionInputs{
        .type = OptionType::Call,
        .underlying = 1.39,
        .strike = 1.40,
        .volatility = 0.12,
        .time_to_expiry = 0.5,
        .domestic_rate = 0.03,
        .foreign_rate = 0.04,
    };
}

}

TEST(GarmanKohlhagen, UsdCadExampleMatchesClosedForm) {
    const OptionInputs in = usdcad_call();
    const double sd = in.volatility * std::sqrt(in.time_to_expiry);
    const double d1 = (std::log(in.underlying / in.strike) +
                       (in.domestic_rate - in.foreign_rate + 0.5 * in.volatility * in.volatility) * in.time_to_expiry) /
                      sd;
    const double d2 = d1 - sd;
    auto n = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    const double expected = in.underlying * std::exp(-in.foreign_rate * in.time_to_expiry) * n(d1) -
                            in.strike * std::exp(-in.domestic_rate * in.time_to_expiry) * n(d2);
    EXPECT_NEAR(gk::price(in).price, expected, 1e-15);
}

TEST(GarmanKohlhagen, PositionValueScalesByForeignNotional) {
    const qk::PricingResult unit = gk::price(usdcad_call());
    const qk::PositionValuation position = qk::scale_to_position(unit, 100000.0, 1.0);
    EXPECT_DOUBLE_EQ(position.total_value, unit.price * 100000.0);
    EXPECT_DOUBLE_EQ(position.greeks.delta, unit.greeks.delta * 100000.0);

    const qk::PositionValuation short_position = qk::scale_to_position(unit, -100000.0, 1.0);
    EXPECT_DOUBLE_EQ(short_position.total_value, -position.total_value);
    EXPECT_DOUBLE_EQ(short_position.greeks.vega, -position.greeks.vega);
}

TEST(GarmanKohlhagen, PutCallParityHoldsAcrossGrid) {
    for (const OptionInputs& in : qk::test::scenario_grid(qk::Model::GarmanKohlhagen)) {
        const double call = gk::price(qk::test::with_type(in, OptionType::Call)).price;
        const double put = gk::price(qk::test::with_type(in, OptionType::Put)).price;
        EXPECT_NEAR(gk::put_call_parity_residual(call, put, in), 0.0, 1e-13);
    }
}

TEST(GarmanKohlhagen, ParityLinksOptionsToForwardContract) {
    const OptionInputs in = usdcad_call();
    const double call = gk::price(in).price;
    const double put = gk::price(qk::test::with_type(in, OptionType::Put)).price;
    const qk::fx_forward::ForwardInputs fwd{
        .spot = in.underlying,
        .domestic_rate = in.domestic_rate,
        .foreign_rate = in.foreign_rate,
        .time_to_maturity = in.time_to_expiry,
    };
    EXPECT_NEAR(call - put, qk::fx_forward::long_forward_present_value(fwd, in.strike, 1.0), 1e-15);
}

TEST(GarmanKohlhagen, ReducesToBlackScholesWhenForeignRateIsZero) {
    for (const OptionInputs& in : qk::test::scenario_grid(qk::Model::BlackScholes)) {
        EXPECT_DOUBLE_EQ(gk::price(in).price, qk::black_scholes::price(in).price);
    }
}

TEST(GarmanKohlhagen, ForeignRhoSignsAreEconomicallyCorrect) {
    const OptionInputs call = usdcad_call();
    EXPECT_LT(gk::price(call).greeks.rho_foreign, 0.0);
    EXPECT_GT(gk::price(call).greeks.rho_domestic, 0.0);
    const OptionInputs put = qk::test::with_type(call, OptionType::Put);
    EXPECT_GT(gk::price(put).greeks.rho_foreign, 0.0);
    EXPECT_LT(gk::price(put).greeks.rho_domestic, 0.0);
}

TEST(GarmanKohlhagen, DeepInTheMoneyEuropeanCallCanHaveNegativeTimeValue) {
    OptionInputs in = usdcad_call();
    in.strike = 1.0;
    in.foreign_rate = 0.08;
    in.time_to_expiry = 2.0;
    const qk::PricingResult result = gk::price(in);
    EXPECT_LT(result.time_value, 0.0);
    EXPECT_GT(result.price, 0.0);
}

TEST(GarmanKohlhagen, RejectsNonPositiveExchangeRates) {
    OptionInputs in = usdcad_call();
    in.underlying = 0.0;
    EXPECT_THROW((void)gk::price(in), std::invalid_argument);
    in.underlying = 1.39;
    in.strike = -1.4;
    EXPECT_THROW((void)gk::price(in), std::invalid_argument);
}

TEST(FxForward, CoveredInterestParity) {
    const qk::fx_forward::ForwardInputs in{
        .spot = 1.39,
        .domestic_rate = 0.03,
        .foreign_rate = 0.04,
        .time_to_maturity = 0.5,
    };
    EXPECT_NEAR(qk::fx_forward::forward_rate(in), 1.39 * std::exp(-0.005), 1e-15);
    EXPECT_LT(qk::fx_forward::forward_rate(in), in.spot);
}

TEST(FxForward, PresentValueOfExistingLongForward) {
    const qk::fx_forward::ForwardInputs in{
        .spot = 1.41,
        .domestic_rate = 0.03,
        .foreign_rate = 0.04,
        .time_to_maturity = 0.25,
    };
    const double contracted = 1.38;
    const double notional = 1'000'000.0;
    const double expected = notional * (qk::fx_forward::forward_rate(in) - contracted) * std::exp(-0.03 * 0.25);
    const double pv = qk::fx_forward::long_forward_present_value(in, contracted, notional);
    EXPECT_NEAR(pv, expected, 1e-9);
    EXPECT_GT(pv, 0.0);

    const double at_market = qk::fx_forward::long_forward_present_value(in, qk::fx_forward::forward_rate(in), notional);
    EXPECT_NEAR(at_market, 0.0, 1e-9);
}

TEST(FxForward, RejectsInvalidInputs) {
    qk::fx_forward::ForwardInputs in{.spot = -1.0, .domestic_rate = 0.0, .foreign_rate = 0.0, .time_to_maturity = 1.0};
    EXPECT_THROW((void)qk::fx_forward::forward_rate(in), std::invalid_argument);
    in.spot = 1.3;
    in.time_to_maturity = -1.0;
    EXPECT_THROW((void)qk::fx_forward::forward_rate(in), std::invalid_argument);
}
