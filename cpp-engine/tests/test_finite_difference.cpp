#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <utility>

#include "quantkernel/greeks/finite_difference.hpp"
#include "test_support.hpp"

using qk::Model;
using qk::OptionInputs;
using qk::OptionType;

namespace {

void expect_greeks_close(const qk::Greeks& analytical, const qk::Greeks& numerical, double relative,
                         double absolute, const OptionInputs& in) {
    const auto rows = qk::compare_greeks(analytical, numerical);
    for (const auto& row : rows) {
        EXPECT_LE(row.absolute_error, qk::test::scaled_tolerance(row.analytical, relative, absolute))
            << row.greek << " analytical=" << row.analytical << " numerical=" << row.numerical
            << " type=" << qk::to_string(in.type) << " S=" << in.underlying << " K=" << in.strike
            << " vol=" << in.volatility << " T=" << in.time_to_expiry << " rd=" << in.domestic_rate
            << " rf=" << in.foreign_rate;
    }
}

}

class FiniteDifferenceAgreement : public ::testing::TestWithParam<Model> {};

TEST_P(FiniteDifferenceAgreement, AnalyticalGreeksMatchCentralDifferences) {
    const auto engine = qk::make_engine(GetParam());
    const qk::BumpSizes validation_bumps{
        .underlying_relative = 1e-4,
        .volatility = 1e-5,
        .rate = 1e-5,
        .time = 1e-5,
    };
    for (const OptionInputs& in : qk::test::scenario_grid(GetParam())) {
        const qk::Greeks analytical = engine->price(in).greeks;
        const qk::FiniteDifferenceGreeks fd = qk::finite_difference_greeks(*engine, in, validation_bumps);
        EXPECT_EQ(fd.vega_scheme, qk::DifferenceScheme::Central);
        EXPECT_EQ(fd.theta_scheme, qk::DifferenceScheme::Central);
        expect_greeks_close(analytical, fd.greeks, 1e-5, 1e-7, in);
    }
}

INSTANTIATE_TEST_SUITE_P(AllModels, FiniteDifferenceAgreement,
                         ::testing::Values(Model::BlackScholes, Model::GarmanKohlhagen, Model::Black76),
                         [](const auto& info) {
                             switch (info.param) {
                                 case Model::BlackScholes:
                                     return std::string("BlackScholes");
                                 case Model::GarmanKohlhagen:
                                     return std::string("GarmanKohlhagen");
                                 case Model::Black76:
                                     return std::string("Black76");
                             }
                             return std::string("Unknown");
                         });

TEST(FiniteDifference, UsesOneSidedVegaNearZeroVolatility) {
    const auto engine = qk::make_engine(Model::BlackScholes);
    const OptionInputs in{
        .type = OptionType::Call,
        .underlying = 100.0,
        .strike = 100.0,
        .volatility = 5e-5,
        .time_to_expiry = 1.0,
        .domestic_rate = 0.0,
    };
    const qk::FiniteDifferenceGreeks fd = qk::finite_difference_greeks(*engine, in);
    EXPECT_EQ(fd.vega_scheme, qk::DifferenceScheme::ForwardOneSided);
    EXPECT_NEAR(fd.greeks.vega, engine->price(in).greeks.vega, 1e-6);
}

TEST(FiniteDifference, UsesOneSidedThetaNearExpiry) {
    const auto engine = qk::make_engine(Model::BlackScholes);
    const OptionInputs in{
        .type = OptionType::Call,
        .underlying = 100.0,
        .strike = 80.0,
        .volatility = 0.2,
        .time_to_expiry = 5e-6,
        .domestic_rate = 0.05,
    };
    const qk::FiniteDifferenceGreeks fd = qk::finite_difference_greeks(*engine, in);
    EXPECT_EQ(fd.theta_scheme, qk::DifferenceScheme::ForwardOneSided);
    const double analytical = engine->price(in).greeks.theta;
    EXPECT_NEAR(analytical, -0.05 * 80.0 * std::exp(-0.05 * 5e-6), 1e-9);
    EXPECT_NEAR(fd.greeks.theta, analytical, 1e-6);
}

TEST(FiniteDifference, CentralDifferenceErrorShrinksQuadratically) {
    const auto engine = qk::make_engine(Model::GarmanKohlhagen);
    const OptionInputs in{
        .type = OptionType::Call,
        .underlying = 1.39,
        .strike = 1.40,
        .volatility = 0.12,
        .time_to_expiry = 0.5,
        .domestic_rate = 0.03,
        .foreign_rate = 0.04,
    };
    const double exact = engine->price(in).greeks.delta;
    auto delta_error = [&](double h) {
        qk::BumpSizes bumps;
        bumps.underlying_relative = h;
        return std::abs(qk::finite_difference_greeks(*engine, in, bumps).greeks.delta - exact);
    };
    const double coarse = delta_error(1e-2);
    const double fine = delta_error(1e-3);
    EXPECT_GT(coarse / fine, 50.0);
    EXPECT_LT(coarse / fine, 200.0);
}

TEST(FiniteDifference, VegaAndRhoTruncationErrorIsSecondOrderInLowVolLongDatedCase) {
    const auto engine = qk::make_engine(Model::BlackScholes);
    const OptionInputs in{
        .type = OptionType::Put,
        .underlying = 100.0,
        .strike = 60.0,
        .volatility = 0.08,
        .time_to_expiry = 7.0,
        .domestic_rate = -0.01,
    };
    const qk::Greeks exact = engine->price(in).greeks;
    auto errors = [&](double h) {
        const qk::BumpSizes bumps{.underlying_relative = 1e-4, .volatility = h, .rate = h, .time = 1e-5};
        const qk::Greeks fd = qk::finite_difference_greeks(*engine, in, bumps).greeks;
        return std::pair{std::abs(fd.vega - exact.vega), std::abs(fd.rho_domestic - exact.rho_domestic)};
    };
    const auto [vega_coarse, rho_coarse] = errors(1e-3);
    const auto [vega_fine, rho_fine] = errors(1e-4);
    EXPECT_NEAR(vega_coarse / vega_fine, 100.0, 5.0);
    EXPECT_NEAR(rho_coarse / rho_fine, 100.0, 5.0);
}

TEST(FiniteDifference, RejectsInvalidBumpSizes) {
    const auto engine = qk::make_engine(Model::BlackScholes);
    const OptionInputs in{.type = OptionType::Call,
                          .underlying = 100.0,
                          .strike = 100.0,
                          .volatility = 0.2,
                          .time_to_expiry = 1.0,
                          .domestic_rate = 0.01};
    qk::BumpSizes bad;
    bad.underlying_relative = 0.0;
    EXPECT_THROW((void)qk::finite_difference_greeks(*engine, in, bad), std::invalid_argument);
    bad = {};
    bad.underlying_relative = 1.5;
    EXPECT_THROW((void)qk::finite_difference_greeks(*engine, in, bad), std::invalid_argument);
    bad = {};
    bad.volatility = -1e-4;
    EXPECT_THROW((void)qk::finite_difference_greeks(*engine, in, bad), std::invalid_argument);
}
