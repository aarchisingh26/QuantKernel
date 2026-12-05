#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>

#include "quantkernel/core/validation.hpp"
#include "quantkernel/engine/pricing_engine.hpp"
#include "quantkernel/volatility/implied_volatility.hpp"
#include "test_support.hpp"

using qk::ImpliedVolatilityStatus;
using qk::Model;
using qk::OptionInputs;
using qk::OptionType;
using qk::SolverMethod;

namespace {

const qk::SolverSettings kSettings{};

OptionInputs make_inputs(Model model, OptionType type, double vol, double moneyness, double t) {
    const double s = qk::test::base_underlying(model);
    return OptionInputs{
        .type = type,
        .underlying = s,
        .strike = s * moneyness,
        .volatility = vol,
        .time_to_expiry = t,
        .domestic_rate = 0.03,
        .foreign_rate = model == Model::GarmanKohlhagen ? 0.04 : 0.0,
    };
}

bool identifiable(double vega) {
    return vega > 0.0 && kSettings.price_tolerance / vega <= kSettings.max_volatility_uncertainty;
}

}

class ImpliedVolatility : public ::testing::TestWithParam<Model> {};

TEST_P(ImpliedVolatility, RoundTripRecoversVolatilityWheneverIdentifiable) {
    const auto engine = qk::make_engine(GetParam());
    int identified = 0;
    int flat = 0;
    for (SolverMethod method : {SolverMethod::Bisection, SolverMethod::Newton}) {
        for (OptionType type : {OptionType::Call, OptionType::Put}) {
            for (double vol : {0.01, 0.05, 0.2, 0.5, 1.0, 3.0}) {
                for (double m : {0.5, 0.8, 1.0, 1.25, 2.0}) {
                    for (double t : {1.0 / 365.0, 0.25, 1.0, 5.0}) {
                        const OptionInputs in = make_inputs(GetParam(), type, vol, m, t);
                        const qk::PricingResult reference = engine->price(in);
                        const qk::ImpliedVolatilityResult r =
                            qk::implied_volatility(*engine, reference.price, in, method, kSettings);
                        const std::string where = std::string(qk::to_string(method)) + " " + qk::test::describe(in);
                        if (identifiable(reference.greeks.vega)) {
                            ++identified;
                            ASSERT_EQ(r.status, ImpliedVolatilityStatus::Converged) << where;
                            EXPECT_NEAR(r.volatility, vol, kSettings.max_volatility_uncertainty) << where;
                            if (method == SolverMethod::Newton) {
                                EXPECT_EQ(r.bisection_steps, 0) << where;
                                EXPECT_LE(r.iterations, 25) << where;
                            }
                        } else {
                            ++flat;
                            EXPECT_EQ(r.status, ImpliedVolatilityStatus::NotIdentifiable) << where;
                        }
                    }
                }
            }
        }
    }
    EXPECT_GE(identified, 250);
    EXPECT_GT(flat, 0);
}

TEST_P(ImpliedVolatility, InfeasibleAndDegeneratePricesReturnExplicitStatuses) {
    const auto engine = qk::make_engine(GetParam());
    const OptionInputs in = make_inputs(GetParam(), OptionType::Call, 0.3, 0.9, 1.0);
    const qk::PriceBounds bounds = qk::no_arbitrage_bounds(GetParam(), in);
    const double s = in.underlying;
    for (SolverMethod method : {SolverMethod::Bisection, SolverMethod::Newton}) {
        const auto status = [&](double price, const OptionInputs& case_inputs) {
            return qk::implied_volatility(*engine, price, case_inputs, method).status;
        };
        EXPECT_EQ(status(bounds.lower - 1e-6 * s, in), ImpliedVolatilityStatus::BelowLowerBound);
        EXPECT_EQ(status(-1.0, in), ImpliedVolatilityStatus::BelowLowerBound);
        EXPECT_EQ(status(bounds.upper + 1e-6 * s, in), ImpliedVolatilityStatus::AboveUpperBound);
        EXPECT_EQ(status(bounds.lower, in), ImpliedVolatilityStatus::NotIdentifiable);
        EXPECT_EQ(status(bounds.upper, in), ImpliedVolatilityStatus::NotIdentifiable);
        OptionInputs expired = in;
        expired.time_to_expiry = 0.0;
        EXPECT_EQ(status(0.2 * s, expired), ImpliedVolatilityStatus::NotIdentifiable);
        EXPECT_EQ(status(0.05 * s, expired), ImpliedVolatilityStatus::BelowLowerBound);
        OptionInputs very_high = in;
        very_high.volatility = 12.0;
        EXPECT_EQ(status(engine->price(very_high).price, in), ImpliedVolatilityStatus::OutsideSearchRange);
    }
}

TEST_P(ImpliedVolatility, PricesStayInsideNoArbitrageBounds) {
    const auto engine = qk::make_engine(GetParam());
    for (OptionType type : {OptionType::Call, OptionType::Put}) {
        for (double vol : {0.0, 0.05, 0.5, 3.0}) {
            for (double m : {0.5, 1.0, 2.0}) {
                for (double t : {0.0, 0.25, 5.0}) {
                    const OptionInputs in = make_inputs(GetParam(), type, vol, m, t);
                    const qk::PriceBounds b = qk::no_arbitrage_bounds(GetParam(), in);
                    const double price = engine->price(in).price;
                    const double slack = 1e-12 * in.underlying;
                    EXPECT_GE(price, b.lower - slack) << qk::test::describe(in);
                    EXPECT_LE(price, b.upper + slack) << qk::test::describe(in);
                    if (vol == 0.0) {
                        EXPECT_NEAR(price, b.lower, 1e-14 * in.underlying) << qk::test::describe(in);
                    }
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(AllModels, ImpliedVolatility,
                         ::testing::Values(Model::BlackScholes, Model::GarmanKohlhagen, Model::Black76),
                         [](const auto& param_info) { return qk::test::model_test_name(param_info.param); });

TEST(ImpliedVolatilitySolver, NewtonFallsBackToBisectionFromPoorGuess) {
    const auto engine = qk::make_engine(Model::BlackScholes);
    const OptionInputs in = make_inputs(Model::BlackScholes, OptionType::Call, 0.15, 1.3, 0.5);
    const double target = engine->price(in).price;
    for (double guess : {9.9, 1e-9}) {
        const qk::ImpliedVolatilityResult r =
            qk::implied_volatility(*engine, target, in, SolverMethod::Newton, kSettings, guess);
        ASSERT_TRUE(r.converged());
        EXPECT_GT(r.bisection_steps, 0);
        EXPECT_NEAR(r.volatility, 0.15, 1e-10);
    }
}

TEST(ImpliedVolatilitySolver, IterationLimitIsReportedAndValueThrows) {
    const auto engine = qk::make_engine(Model::BlackScholes);
    const OptionInputs in = make_inputs(Model::BlackScholes, OptionType::Put, 0.3, 1.1, 1.0);
    qk::SolverSettings few = kSettings;
    few.max_iterations = 3;
    const qk::ImpliedVolatilityResult r =
        qk::implied_volatility(*engine, engine->price(in).price, in, SolverMethod::Bisection, few);
    EXPECT_EQ(r.status, ImpliedVolatilityStatus::MaxIterations);
    EXPECT_EQ(r.iterations, 3);
    EXPECT_FALSE(r.converged());
    try {
        (void)r.value();
        FAIL() << "expected ImpliedVolatilityError";
    } catch (const qk::ImpliedVolatilityError& error) {
        EXPECT_EQ(error.result().status, ImpliedVolatilityStatus::MaxIterations);
        EXPECT_STREQ(error.what(), "implied_volatility: max_iterations (bisection)");
    }
}

TEST(ImpliedVolatilitySolver, InvalidInputsThrowValidationError) {
    const auto bs = qk::make_engine(Model::BlackScholes);
    const OptionInputs good = make_inputs(Model::BlackScholes, OptionType::Call, 0.2, 1.0, 1.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)qk::implied_volatility(*bs, nan, good), qk::ValidationError);
    OptionInputs bad = good;
    bad.underlying = -1.0;
    EXPECT_THROW((void)qk::implied_volatility(*bs, 5.0, bad), qk::ValidationError);
    bad = good;
    bad.foreign_rate = 0.02;
    EXPECT_THROW((void)qk::implied_volatility(*bs, 5.0, bad), qk::ValidationError);
    qk::SolverSettings inverted = kSettings;
    inverted.min_volatility = 1.0;
    inverted.max_volatility = 0.5;
    EXPECT_THROW((void)qk::implied_volatility(*bs, 5.0, good, SolverMethod::Newton, inverted), qk::ValidationError);
    qk::SolverSettings none = kSettings;
    none.max_iterations = 0;
    EXPECT_THROW((void)qk::implied_volatility(*bs, 5.0, good, SolverMethod::Newton, none), qk::ValidationError);
    EXPECT_THROW((void)qk::implied_volatility(*bs, 5.0, good, SolverMethod::Newton, kSettings, nan),
                 qk::ValidationError);
}

TEST(ImpliedVolatilitySolver, InputVolatilityIsIgnored) {
    const auto gk = qk::make_engine(Model::GarmanKohlhagen);
    OptionInputs in = make_inputs(Model::GarmanKohlhagen, OptionType::Put, 0.11, 1.05, 0.5);
    const double target = gk->price(in).price;
    const double a = qk::implied_volatility(*gk, target, in).value();
    in.volatility = 2.5;
    EXPECT_EQ(qk::implied_volatility(*gk, target, in).value(), a);
}
