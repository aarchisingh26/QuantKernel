#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "quantkernel/core/validation.hpp"
#include "quantkernel/engine/pricing_engine.hpp"
#include "quantkernel/math/normal.hpp"
#include "quantkernel/montecarlo/monte_carlo.hpp"
#include "test_support.hpp"

using qk::Model;
using qk::MonteCarloSettings;
using qk::OptionInputs;
using qk::OptionType;

namespace {

OptionInputs contract(Model model, OptionType type = OptionType::Call) {
    switch (model) {
        case Model::BlackScholes:
            return {.type = type, .underlying = 100.0, .strike = 105.0, .volatility = 0.2, .time_to_expiry = 0.75, .domestic_rate = 0.04};
        case Model::GarmanKohlhagen:
            return {.type = type, .underlying = 1.39, .strike = 1.40, .volatility = 0.12, .time_to_expiry = 0.5, .domestic_rate = 0.03, .foreign_rate = 0.04};
        case Model::Black76:
            return {.type = type, .underlying = 72.5, .strike = 75.0, .volatility = 0.35, .time_to_expiry = 0.5, .domestic_rate = 0.045};
    }
    return {};
}

double analytical(Model model, const OptionInputs& in) {
    return qk::make_engine(model)->price(in).price;
}

MonteCarloSettings settings(std::uint64_t paths, std::uint64_t seed, std::uint32_t steps = 1) {
    return MonteCarloSettings{.paths = paths, .time_steps = steps, .seed = seed, .confidence_level = 0.95};
}

}

class MonteCarlo : public ::testing::TestWithParam<Model> {};

TEST_P(MonteCarlo, FixedSeedReproducesBitForBit) {
    const OptionInputs in = contract(GetParam());
    const auto a = qk::monte_carlo_price(GetParam(), in, settings(50'000, 99));
    const auto b = qk::monte_carlo_price(GetParam(), in, settings(50'000, 99));
    const auto c = qk::monte_carlo_price(GetParam(), in, settings(50'000, 100));
    EXPECT_EQ(a.price, b.price);
    EXPECT_EQ(a.standard_error, b.standard_error);
    EXPECT_EQ(a.confidence_lower, b.confidence_lower);
    EXPECT_NE(a.price, c.price);
    EXPECT_EQ(a.observations, 50'000U);
    EXPECT_EQ(a.seed, 99U);
    EXPECT_GE(a.elapsed_seconds, 0.0);
}

TEST_P(MonteCarlo, ConfidenceIntervalIsPriceplusMinusZTimesStandardError) {
    const OptionInputs in = contract(GetParam());
    for (double level : {0.5, 0.9, 0.95, 0.99}) {
        MonteCarloSettings s = settings(20'000, 5);
        s.confidence_level = level;
        const auto r = qk::monte_carlo_price(GetParam(), in, s);
        const double z = qk::math::norm_ppf(0.5 + 0.5 * level);
        EXPECT_NEAR(r.confidence_upper - r.price, z * r.standard_error, 1e-15 * r.price);
        EXPECT_NEAR(r.price - r.confidence_lower, z * r.standard_error, 1e-15 * r.price);
        EXPECT_EQ(r.confidence_level, level);
    }
}

TEST_P(MonteCarlo, ZeroVolatilityGivesExactDiscountedForwardPayoff) {
    for (OptionType type : {OptionType::Call, OptionType::Put}) {
        for (double moneyness : {0.8, 1.2}) {
            OptionInputs in = contract(GetParam(), type);
            in.volatility = 0.0;
            in.strike = in.underlying * moneyness;
            const auto r = qk::monte_carlo_price(GetParam(), in, settings(1'000, 3));
            EXPECT_NEAR(r.price, analytical(GetParam(), in), 1e-14 * in.underlying);
            EXPECT_EQ(r.standard_error, 0.0);
            EXPECT_EQ(r.discount_factor, std::exp(-in.domestic_rate * in.time_to_expiry));
        }
    }
}

TEST_P(MonteCarlo, AtExpiryPriceIsIntrinsic) {
    OptionInputs in = contract(GetParam(), OptionType::Put);
    in.time_to_expiry = 0.0;
    const auto r = qk::monte_carlo_price(GetParam(), in, settings(1'000, 3));
    EXPECT_EQ(r.price, std::max(in.strike - in.underlying, 0.0));
    EXPECT_EQ(r.standard_error, 0.0);
}

TEST_P(MonteCarlo, DiscountedUnderlyingIsAMartingale) {
    OptionInputs in = contract(GetParam());
    in.strike = 1e-9 * in.underlying;
    const auto r = qk::monte_carlo_price(GetParam(), in, settings(400'000, 17));
    const double carry = std::exp(-qk::carry_yield(GetParam(), in) * in.time_to_expiry);
    const double expected = in.underlying * carry - in.strike * r.discount_factor;
    EXPECT_NEAR(r.price, expected, 4.0 * r.standard_error);
}

TEST_P(MonteCarlo, PathSteppingMatchesTerminalSamplingInDistribution) {
    const OptionInputs in = contract(GetParam());
    const double exact = analytical(GetParam(), in);
    const auto stepped = qk::monte_carlo_price(GetParam(), in, settings(200'000, 21, 12));
    EXPECT_NEAR(stepped.price, exact, 4.0 * stepped.standard_error);
    EXPECT_EQ(stepped.time_steps, 12U);
}

TEST_P(MonteCarlo, ConfidenceIntervalCoverageAndZScoresOverRepeatedSeeds) {
    const OptionInputs in = contract(GetParam());
    const double exact = analytical(GetParam(), in);
    constexpr int kSeeds = 1000;
    int covered = 0;
    qk::RunningStatistics z_scores;
    for (int seed = 1; seed <= kSeeds; ++seed) {
        const auto r = qk::monte_carlo_price(GetParam(), in, settings(10'000, static_cast<std::uint64_t>(seed)));
        covered += r.contains(exact) ? 1 : 0;
        z_scores.add((r.price - exact) / r.standard_error);
    }
    const double coverage = static_cast<double>(covered) / kSeeds;
    const double binomial_sd = std::sqrt(0.95 * 0.05 / kSeeds);
    EXPECT_NEAR(coverage, 0.95, 3.0 * binomial_sd);
    EXPECT_NEAR(z_scores.mean(), 0.0, 3.0 / std::sqrt(kSeeds));
    EXPECT_NEAR(std::sqrt(z_scores.sample_variance()), 1.0, 0.1);
}

TEST_P(MonteCarlo, ErrorShrinksLikeOneOverSquareRootOfPaths) {
    const OptionInputs in = contract(GetParam());
    const double exact = analytical(GetParam(), in);
    constexpr int kSeeds = 200;
    std::vector<double> log_n;
    std::vector<double> log_rmse;
    double previous_se = 0.0;
    for (std::uint64_t paths : {1'000U, 4'000U, 16'000U, 64'000U}) {
        double squared = 0.0;
        double se = 0.0;
        for (int seed = 1; seed <= kSeeds; ++seed) {
            const auto r = qk::monte_carlo_price(GetParam(), in, settings(paths, 10'000U + static_cast<std::uint64_t>(seed)));
            squared += (r.price - exact) * (r.price - exact);
            se += r.standard_error;
        }
        se /= kSeeds;
        if (previous_se > 0.0) {
            EXPECT_NEAR(se / previous_se, 0.5, 0.02) << paths;
        }
        previous_se = se;
        log_n.push_back(std::log(static_cast<double>(paths)));
        log_rmse.push_back(0.5 * std::log(squared / kSeeds));
    }
    const double mx = (log_n.front() + log_n.back()) / 2.0;
    double num = 0.0;
    double den = 0.0;
    double my = 0.0;
    for (double y : log_rmse) {
        my += y / static_cast<double>(log_rmse.size());
    }
    for (std::size_t i = 0; i < log_n.size(); ++i) {
        num += (log_n[i] - mx) * (log_rmse[i] - my);
        den += (log_n[i] - mx) * (log_n[i] - mx);
    }
    EXPECT_NEAR(num / den, -0.5, 0.1);
}

INSTANTIATE_TEST_SUITE_P(AllModels, MonteCarlo,
                         ::testing::Values(Model::BlackScholes, Model::GarmanKohlhagen, Model::Black76),
                         [](const auto& param_info) { return qk::test::model_test_name(param_info.param); });

TEST(MonteCarloEngine, OneMillionPathsWithoutStoringPaths) {
    const OptionInputs in = contract(Model::GarmanKohlhagen);
    const auto r = qk::monte_carlo_price(Model::GarmanKohlhagen, in, settings(1'000'000, 2026));
    EXPECT_EQ(r.observations, 1'000'000U);
    EXPECT_NEAR(r.price, analytical(Model::GarmanKohlhagen, in), 4.0 * r.standard_error);
    EXPECT_LT(r.standard_error / r.price, 0.003);
}

TEST(MonteCarloEngine, SimulatedPathsShareTheStreamUsedForPricing) {
    const OptionInputs in = contract(Model::BlackScholes);
    const auto paths = qk::simulate_paths(Model::BlackScholes, in, 500, 6, 77);
    ASSERT_EQ(paths.size(), 500U);
    qk::RunningStatistics payoffs;
    for (const auto& path : paths) {
        ASSERT_EQ(path.size(), 7U);
        EXPECT_EQ(path.front(), in.underlying);
        payoffs.add(std::max(path.back() - in.strike, 0.0));
    }
    const auto r = qk::monte_carlo_price(Model::BlackScholes, in, settings(500, 77, 6));
    EXPECT_NEAR(r.price, r.discount_factor * payoffs.mean(), 1e-12 * r.price);
}

TEST(MonteCarloEngine, InvalidSettingsAndInputsThrow) {
    const OptionInputs good = contract(Model::BlackScholes);
    EXPECT_THROW((void)qk::monte_carlo_price(Model::BlackScholes, good, settings(1, 1)), qk::ValidationError);
    EXPECT_THROW((void)qk::monte_carlo_price(Model::BlackScholes, good, settings(100, 1, 0)), qk::ValidationError);
    MonteCarloSettings bad_level = settings(100, 1);
    bad_level.confidence_level = 1.0;
    EXPECT_THROW((void)qk::monte_carlo_price(Model::BlackScholes, good, bad_level), qk::ValidationError);
    OptionInputs bad = good;
    bad.volatility = -0.1;
    EXPECT_THROW((void)qk::monte_carlo_price(Model::BlackScholes, bad, settings(100, 1)), qk::ValidationError);
    bad = good;
    bad.foreign_rate = 0.02;
    EXPECT_THROW((void)qk::monte_carlo_price(Model::BlackScholes, bad, settings(100, 1)), qk::ValidationError);
    EXPECT_THROW((void)qk::simulate_paths(Model::Black76, good, 0, 4, 1), qk::ValidationError);
}
