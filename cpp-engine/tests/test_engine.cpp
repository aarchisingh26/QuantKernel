#include <gtest/gtest.h>

#include "quantkernel/core/conventions.hpp"
#include "quantkernel/engine/pricing_engine.hpp"
#include "quantkernel/models/black76.hpp"
#include "quantkernel/models/black_scholes.hpp"
#include "quantkernel/models/garman_kohlhagen.hpp"
#include "test_support.hpp"

using qk::Model;

TEST(PricingEngineFactory, CreatesEngineForEachModel) {
    for (Model m : {Model::BlackScholes, Model::GarmanKohlhagen, Model::Black76}) {
        const auto engine = qk::make_engine(m);
        ASSERT_NE(engine, nullptr);
        EXPECT_EQ(engine->model(), m);
    }
    EXPECT_EQ(qk::make_engine(Model::BlackScholes)->name(), "Black-Scholes");
    EXPECT_EQ(qk::make_engine(Model::GarmanKohlhagen)->name(), "Garman-Kohlhagen");
    EXPECT_EQ(qk::make_engine(Model::Black76)->name(), "Black-76");
    EXPECT_TRUE(qk::make_engine(Model::GarmanKohlhagen)->uses_foreign_rate());
    EXPECT_FALSE(qk::make_engine(Model::Black76)->uses_foreign_rate());
}

TEST(PricingEngineFactory, ParsesModelNames) {
    EXPECT_EQ(qk::parse_model("black_scholes"), Model::BlackScholes);
    EXPECT_EQ(qk::parse_model("Garman-Kohlhagen"), Model::GarmanKohlhagen);
    EXPECT_EQ(qk::parse_model("black76"), Model::Black76);
    EXPECT_FALSE(qk::parse_model("heston").has_value());
}

TEST(PricingEngine, PolymorphicCallMatchesDirectFunction) {
    const auto bs = qk::make_engine(Model::BlackScholes);
    const auto gk = qk::make_engine(Model::GarmanKohlhagen);
    const auto b76 = qk::make_engine(Model::Black76);
    for (const auto& in : qk::test::scenario_grid(Model::BlackScholes)) {
        EXPECT_EQ(bs->price(in).price, qk::black_scholes::price(in).price);
    }
    for (const auto& in : qk::test::scenario_grid(Model::GarmanKohlhagen)) {
        EXPECT_EQ(gk->price(in).price, qk::garman_kohlhagen::price(in).price);
    }
    for (const auto& in : qk::test::scenario_grid(Model::Black76)) {
        EXPECT_EQ(b76->price(in).price, qk::black76::price(in).price);
    }
}

TEST(PricingEngine, ParityResidualThroughInterface) {
    for (Model m : {Model::BlackScholes, Model::GarmanKohlhagen, Model::Black76}) {
        const auto engine = qk::make_engine(m);
        for (const auto& in : qk::test::scenario_grid(m)) {
            const double call = engine->price(qk::test::with_type(in, qk::OptionType::Call)).price;
            const double put = engine->price(qk::test::with_type(in, qk::OptionType::Put)).price;
            EXPECT_NEAR(engine->put_call_parity_residual(call, put, in), 0.0, 1e-11 * in.underlying);
        }
    }
}

TEST(ReportingConventions, ConvertsToDisplayUnits) {
    const qk::Greeks raw{
        .delta = 0.5, .gamma = 0.02, .vega = 12.0, .theta = -3.65, .rho_domestic = 20.0, .rho_foreign = -25.0};
    const qk::ReportedGreeks reported = qk::to_reporting_units(raw);
    EXPECT_DOUBLE_EQ(reported.delta, 0.5);
    EXPECT_DOUBLE_EQ(reported.gamma, 0.02);
    EXPECT_DOUBLE_EQ(reported.vega_per_vol_point, 0.12);
    EXPECT_DOUBLE_EQ(reported.theta_per_calendar_day, -0.01);
    EXPECT_DOUBLE_EQ(reported.rho_domestic_per_bp, 0.002);
    EXPECT_DOUBLE_EQ(reported.rho_foreign_per_bp, -0.0025);
}

TEST(ReportingConventions, VegaPerPointMatchesRepricingOnePointBump) {
    const auto engine = qk::make_engine(Model::GarmanKohlhagen);
    qk::OptionInputs in{.type = qk::OptionType::Call,
                        .underlying = 1.39,
                        .strike = 1.40,
                        .volatility = 0.12,
                        .time_to_expiry = 0.5,
                        .domestic_rate = 0.03,
                        .foreign_rate = 0.04};
    const qk::PricingResult base = engine->price(in);
    in.volatility += 0.01;
    const double repriced_change = engine->price(in).price - base.price;
    EXPECT_NEAR(qk::to_reporting_units(base.greeks).vega_per_vol_point, repriced_change, 1e-5);
}
