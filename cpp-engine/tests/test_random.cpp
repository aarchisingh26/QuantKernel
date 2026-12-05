#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "quantkernel/core/validation.hpp"
#include "quantkernel/math/normal.hpp"
#include "quantkernel/montecarlo/monte_carlo.hpp"
#include "quantkernel/random/xoshiro256.hpp"
#include "test_support.hpp"

using qk::random::SplitMix64;
using qk::random::Xoshiro256StarStar;

TEST(SplitMix64, MatchesPublishedReferenceOutputs) {
    SplitMix64 mixer(1234567);
    const std::vector<std::uint64_t> expected{6457827717110365317ULL, 3203168211198807973ULL,
                                              9817491932198370423ULL, 4593380528125082431ULL,
                                              16408922859458223821ULL};
    for (std::uint64_t value : expected) {
        EXPECT_EQ(mixer.next(), value);
    }
}

TEST(Xoshiro256StarStar, MatchesReferenceImplementationOutputs) {
    auto generator = Xoshiro256StarStar::from_state({1, 2, 3, 4});
    const std::vector<std::uint64_t> expected{11520ULL, 0ULL, 1509978240ULL, 1215971899390074240ULL,
                                              1216172134540287360ULL, 607988272756665600ULL};
    for (std::uint64_t value : expected) {
        EXPECT_EQ(generator.next(), value);
    }
}

TEST(Xoshiro256StarStar, SameSeedSameStreamDifferentSeedDifferentStream) {
    Xoshiro256StarStar a(2024);
    Xoshiro256StarStar b(2024);
    Xoshiro256StarStar c(2025);
    int differences = 0;
    for (int i = 0; i < 1000; ++i) {
        const std::uint64_t x = a.next();
        EXPECT_EQ(x, b.next());
        differences += x != c.next() ? 1 : 0;
    }
    EXPECT_EQ(differences, 1000);
}

TEST(Xoshiro256StarStar, UniformsAreStrictlyInsideUnitIntervalWithCorrectMoments) {
    Xoshiro256StarStar generator(7);
    qk::RunningStatistics stats;
    constexpr int kSamples = 1'000'000;
    double low = 1.0;
    double high = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        const double u = generator.uniform();
        low = std::min(low, u);
        high = std::max(high, u);
        stats.add(u);
    }
    EXPECT_GT(low, 0.0);
    EXPECT_LT(high, 1.0);
    const double se_mean = std::sqrt(1.0 / 12.0 / kSamples);
    EXPECT_NEAR(stats.mean(), 0.5, 4.0 * se_mean);
    EXPECT_NEAR(stats.sample_variance(), 1.0 / 12.0, 4.0 * std::sqrt(1.0 / 180.0 / kSamples));
    EXPECT_EQ(Xoshiro256StarStar::from_state({0, 0, 0, 0}).uniform(), 0x1.0p-54);
}

TEST(Xoshiro256StarStar, NormalsHaveStandardNormalMoments) {
    Xoshiro256StarStar generator(11);
    constexpr int kSamples = 1'000'000;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;
    double s4 = 0.0;
    int below_minus_1_96 = 0;
    for (int i = 0; i < kSamples; ++i) {
        const double z = generator.normal();
        s1 += z;
        s2 += z * z;
        s3 += z * z * z;
        s4 += z * z * z * z;
        below_minus_1_96 += z < -1.959963984540054 ? 1 : 0;
    }
    const double n = kSamples;
    EXPECT_NEAR(s1 / n, 0.0, 4.0 / std::sqrt(n));
    EXPECT_NEAR(s2 / n, 1.0, 4.0 * std::sqrt(2.0 / n));
    EXPECT_NEAR(s3 / n, 0.0, 4.0 * std::sqrt(15.0 / n));
    EXPECT_NEAR(s4 / n, 3.0, 4.0 * std::sqrt(96.0 / n));
    EXPECT_NEAR(below_minus_1_96 / n, 0.025, 4.0 * std::sqrt(0.025 * 0.975 / n));
}

TEST(InverseNormal, Matches50DigitReference) {
    const auto rows = qk::test::read_csv("high_precision_inverse_normal.csv");
    ASSERT_EQ(rows.size(), 26U);
    for (const auto& row : rows) {
        const double p = qk::test::number(row, "p");
        const double expected = qk::test::number(row, "ppf");
        if (expected == 0.0) {
            EXPECT_EQ(qk::math::norm_ppf(p), 0.0);
        } else {
            EXPECT_NEAR(qk::math::norm_ppf(p), expected, 2e-15 * std::abs(expected)) << "p=" << p;
        }
    }
}

TEST(InverseNormal, InvertsTheCdfAndHandlesEndpoints) {
    for (double x = -8.0; x <= 8.0; x += 0.125) {
        const double p = qk::math::norm_cdf(x);
        const double rounding_of_p = 2.0 * std::numeric_limits<double>::epsilon() * p / qk::math::norm_pdf(x);
        const double tolerance = 1e-13 * std::max(1.0, std::abs(x)) + rounding_of_p;
        EXPECT_NEAR(qk::math::norm_ppf(p), x, tolerance) << x;
    }
    for (double p : {0x1.0p-40, 0.0625, 0.25, 0.375}) {
        EXPECT_EQ(qk::math::norm_ppf(p), -qk::math::norm_ppf(1.0 - p)) << p;
    }
    EXPECT_EQ(qk::math::norm_ppf(0.0), -std::numeric_limits<double>::infinity());
    EXPECT_EQ(qk::math::norm_ppf(1.0), std::numeric_limits<double>::infinity());
    EXPECT_THROW((void)qk::math::norm_ppf(-0.1), qk::ValidationError);
    EXPECT_THROW((void)qk::math::norm_ppf(1.5), qk::ValidationError);
    EXPECT_THROW((void)qk::math::norm_ppf(std::numeric_limits<double>::quiet_NaN()), qk::ValidationError);
}
