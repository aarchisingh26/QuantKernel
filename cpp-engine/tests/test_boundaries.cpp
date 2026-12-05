#include <gtest/gtest.h>

#include <cmath>
#include <string>

#include "quantkernel/engine/pricing_engine.hpp"
#include "test_support.hpp"

using qk::Model;
using qk::OptionInputs;
using qk::OptionType;

class BoundarySweep : public ::testing::TestWithParam<Model> {};

TEST_P(BoundarySweep, NoNaNAndFiniteNonNegativePrices) {
    const auto engine = qk::make_engine(GetParam());
    const double s = qk::test::base_underlying(GetParam());
    const bool fx = GetParam() == Model::GarmanKohlhagen;
    int checked = 0;
    for (OptionType type : {OptionType::Call, OptionType::Put}) {
        for (double vol : {0.0, 1e-12, 1e-6, 0.2, 5.0}) {
            for (double t : {0.0, 1e-12, 1.0 / 365.0, 1.0, 50.0}) {
                for (double m : {1e-6, 0.5, 1.0, 2.0, 1e6}) {
                    for (double rd : {-0.05, 0.0, 0.25}) {
                        for (double rf : {-0.05, 0.0, 0.25}) {
                            if (!fx && rf != 0.0) {
                                continue;
                            }
                            const OptionInputs in{
                                .type = type,
                                .underlying = s,
                                .strike = s * m,
                                .volatility = vol,
                                .time_to_expiry = t,
                                .domestic_rate = rd,
                                .foreign_rate = rf,
                            };
                            const qk::PricingResult r = engine->price(in);
                            const std::string where = qk::test::describe(in);
                            ASSERT_TRUE(std::isfinite(r.price)) << where;
                            ASSERT_GE(r.price, 0.0) << where;
                            ASSERT_TRUE(std::isfinite(r.intrinsic_value)) << where;
                            ASSERT_TRUE(std::isfinite(r.time_value)) << where;
                            ASSERT_TRUE(std::isfinite(r.greeks.delta)) << where;
                            ASSERT_TRUE(std::isfinite(r.greeks.vega)) << where;
                            ASSERT_TRUE(std::isfinite(r.greeks.rho_domestic)) << where;
                            ASSERT_TRUE(std::isfinite(r.greeks.rho_foreign)) << where;
                            ASSERT_FALSE(std::isnan(r.greeks.gamma)) << where;
                            ASSERT_FALSE(std::isnan(r.greeks.theta)) << where;
                            ++checked;
                        }
                    }
                }
            }
        }
    }
    EXPECT_GE(checked, 750);
}

TEST_P(BoundarySweep, InfiniteGammaOnlyExactlyAtTheForward) {
    const auto engine = qk::make_engine(GetParam());
    const double s = qk::test::base_underlying(GetParam());
    for (const auto& [vol, t] : {std::pair{0.0, 1.0}, std::pair{0.3, 0.0}}) {
        const OptionInputs at{.type = OptionType::Call, .underlying = s, .strike = s, .volatility = vol, .time_to_expiry = t};
        OptionInputs off = at;
        off.strike = s * 1.01;
        EXPECT_TRUE(std::isinf(engine->price(at).greeks.gamma));
        EXPECT_EQ(engine->price(off).greeks.gamma, 0.0);
        EXPECT_TRUE(std::isfinite(engine->price(at).price));
    }
}

TEST_P(BoundarySweep, PriceConvergesToDeterministicLimit) {
    const auto engine = qk::make_engine(GetParam());
    const double s = qk::test::base_underlying(GetParam());
    OptionInputs in{.type = OptionType::Put, .underlying = s, .strike = s * 1.1, .volatility = 0.0, .time_to_expiry = 1.0, .domestic_rate = 0.02};
    const double limit = engine->price(in).price;
    for (double vol : {1e-3, 1e-5, 1e-7}) {
        in.volatility = vol;
        EXPECT_NEAR(engine->price(in).price, limit, 1e-6 * limit);
    }
}

INSTANTIATE_TEST_SUITE_P(AllModels, BoundarySweep,
                         ::testing::Values(Model::BlackScholes, Model::GarmanKohlhagen, Model::Black76),
                         [](const auto& param_info) { return qk::test::model_test_name(param_info.param); });
