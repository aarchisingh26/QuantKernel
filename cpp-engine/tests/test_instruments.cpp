#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "quantkernel/core/validation.hpp"
#include "quantkernel/instruments/valuation.hpp"
#include "quantkernel/models/black76.hpp"
#include "quantkernel/models/black_scholes.hpp"
#include "quantkernel/models/fx_forward.hpp"
#include "quantkernel/models/garman_kohlhagen.hpp"

using qk::Currency;
using qk::Direction;
using qk::OptionType;

namespace {

const qk::CurrencyPair kUsdCad{.base = Currency::USD, .quote = Currency::CAD};
const qk::FxMarketData kUsdCadMarket{.spot = 1.39, .domestic_rate = 0.03, .foreign_rate = 0.04, .volatility = 0.12};
const qk::FuturesMarketData kWtiMarket{.futures_price = 72.5, .discount_rate = 0.045, .volatility = 0.35};

qk::FxOptionContract usdcad_call(Direction direction) {
    return qk::FxOptionContract{
        .pair = kUsdCad,
        .type = OptionType::Call,
        .strike = 1.40,
        .time_to_expiry = 0.5,
        .foreign_notional = 100'000.0,
        .direction = direction,
    };
}

qk::FuturesOptionContract wti_call(Direction direction) {
    return qk::FuturesOptionContract{
        .type = OptionType::Call,
        .strike = 75.0,
        .time_to_expiry = 0.5,
        .contracts = 10.0,
        .contract_multiplier = 1'000.0,
        .direction = direction,
        .settlement_currency = Currency::USD,
    };
}

}

TEST(CurrencyPair, QuoteCurrencyIsDomestic) {
    EXPECT_EQ(kUsdCad.foreign(), Currency::USD);
    EXPECT_EQ(kUsdCad.domestic(), Currency::CAD);
    EXPECT_EQ(qk::to_string(Currency::CAD), "CAD");
    EXPECT_EQ(qk::to_string(Currency::JPY), "JPY");
}

TEST(ContractValuation, FxOptionSettlesInQuoteCurrencyAndScalesByNotional) {
    const qk::ContractValuation v = qk::value_contract(usdcad_call(Direction::Long), kUsdCadMarket);
    const qk::PricingResult direct = qk::garman_kohlhagen::price(qk::to_option_inputs(usdcad_call(Direction::Long), kUsdCadMarket));
    EXPECT_EQ(v.model, "Garman-Kohlhagen");
    EXPECT_EQ(v.settlement_currency, Currency::CAD);
    EXPECT_DOUBLE_EQ(v.unit.price, direct.price);
    EXPECT_DOUBLE_EQ(v.position.units, 100'000.0);
    EXPECT_DOUBLE_EQ(v.position.total_value, direct.price * 100'000.0);
    EXPECT_NEAR(v.position.total_value, 3852.5734752740013, 1e-8);
    EXPECT_DOUBLE_EQ(v.position.greeks.delta, direct.greeks.delta * 100'000.0);
}

TEST(ContractValuation, ShortPositionMirrorsLong) {
    const qk::ContractValuation l = qk::value_contract(usdcad_call(Direction::Long), kUsdCadMarket);
    const qk::ContractValuation s = qk::value_contract(usdcad_call(Direction::Short), kUsdCadMarket);
    EXPECT_DOUBLE_EQ(s.unit.price, l.unit.price);
    EXPECT_DOUBLE_EQ(s.position.total_value, -l.position.total_value);
    EXPECT_DOUBLE_EQ(s.position.greeks.gamma, -l.position.greeks.gamma);
    EXPECT_DOUBLE_EQ(s.position.greeks.rho_foreign, -l.position.greeks.rho_foreign);
}

TEST(ContractValuation, FuturesOptionUsesContractsTimesMultiplier) {
    const qk::ContractValuation v = qk::value_contract(wti_call(Direction::Long), kWtiMarket);
    const qk::PricingResult direct = qk::black76::price(qk::to_option_inputs(wti_call(Direction::Long), kWtiMarket));
    EXPECT_EQ(v.model, "Black-76");
    EXPECT_EQ(v.settlement_currency, Currency::USD);
    EXPECT_DOUBLE_EQ(v.position.units, 10'000.0);
    EXPECT_DOUBLE_EQ(v.position.total_value, direct.price * 10'000.0);
    EXPECT_NEAR(v.position.total_value, 59'454.25, 0.005);
}

TEST(ContractValuation, NotionalExposureIsNotMarketValue) {
    const qk::PositionSpec spec{.direction = Direction::Long, .quantity = 10.0, .contract_multiplier = 1'000.0, .settlement_currency = Currency::USD};
    EXPECT_DOUBLE_EQ(qk::notional_exposure(spec, 72.5), 725'000.0);
    EXPECT_LT(qk::value_contract(wti_call(Direction::Long), kWtiMarket).position.total_value, 725'000.0);
    qk::PositionSpec short_spec = spec;
    short_spec.direction = Direction::Short;
    EXPECT_DOUBLE_EQ(qk::notional_exposure(short_spec, 72.5), -725'000.0);
}

TEST(ContractValuation, FxForwardMatchesClosedFormAndDirection) {
    const qk::FxForwardContract forward{.pair = kUsdCad, .contracted_rate = 1.38, .time_to_maturity = 0.25, .foreign_notional = 1'000'000.0, .direction = Direction::Long};
    const qk::FxMarketData market{.spot = 1.41, .domestic_rate = 0.03, .foreign_rate = 0.04, .volatility = 0.0};
    const qk::ForwardValuation v = qk::value_contract(forward, market);
    const double expected_forward = 1.41 * std::exp(-0.01 * 0.25);
    EXPECT_EQ(v.settlement_currency, Currency::CAD);
    EXPECT_NEAR(v.forward_rate, expected_forward, 1e-15);
    EXPECT_NEAR(v.unit_value, (expected_forward - 1.38) * std::exp(-0.03 * 0.25), 1e-15);
    EXPECT_NEAR(v.total_value, 1'000'000.0 * v.unit_value, 1e-8);

    qk::FxForwardContract short_forward = forward;
    short_forward.direction = Direction::Short;
    EXPECT_NEAR(qk::value_contract(short_forward, market).total_value, -v.total_value, 1e-8);
}

TEST(ContractValuation, RejectsInvalidContracts) {
    qk::FxOptionContract same_pair = usdcad_call(Direction::Long);
    same_pair.pair = qk::CurrencyPair{.base = Currency::USD, .quote = Currency::USD};
    EXPECT_THROW((void)qk::value_contract(same_pair, kUsdCadMarket), qk::ValidationError);

    qk::FxOptionContract zero_notional = usdcad_call(Direction::Long);
    zero_notional.foreign_notional = 0.0;
    EXPECT_THROW((void)qk::value_contract(zero_notional, kUsdCadMarket), qk::ValidationError);

    qk::FuturesOptionContract bad_multiplier = wti_call(Direction::Long);
    bad_multiplier.contract_multiplier = -1'000.0;
    EXPECT_THROW((void)qk::value_contract(bad_multiplier, kWtiMarket), qk::ValidationError);

    qk::FuturesOptionContract nan_contracts = wti_call(Direction::Long);
    nan_contracts.contracts = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)qk::value_contract(nan_contracts, kWtiMarket), qk::ValidationError);

    const qk::FuturesMarketData negative_futures{.futures_price = -37.63, .discount_rate = 0.0, .volatility = 0.5};
    EXPECT_THROW((void)qk::value_contract(wti_call(Direction::Long), negative_futures), qk::ValidationError);
}

TEST(ValidationError, CarriesStructuredFieldsAndIsAnInvalidArgument) {
    qk::OptionInputs bad{.type = OptionType::Call, .underlying = -1.0, .strike = 100.0, .volatility = 0.2, .time_to_expiry = 1.0};
    try {
        (void)qk::black_scholes::price(bad);
        FAIL() << "expected ValidationError";
    } catch (const qk::ValidationError& error) {
        EXPECT_EQ(error.context(), "Black-Scholes");
        EXPECT_EQ(error.field(), "underlying");
        EXPECT_EQ(error.requirement(), "strictly positive");
        EXPECT_STREQ(error.what(), "Black-Scholes: underlying must be strictly positive");
    }
    EXPECT_THROW((void)qk::black_scholes::price(bad), std::invalid_argument);
}
