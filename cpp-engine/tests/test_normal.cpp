#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "quantkernel/math/normal.hpp"

using qk::math::norm_cdf;
using qk::math::norm_pdf;

TEST(NormalDistribution, CdfAtZeroIsOneHalf) {
    EXPECT_DOUBLE_EQ(norm_cdf(0.0), 0.5);
}

TEST(NormalDistribution, CdfMatchesKnownQuantiles) {
    EXPECT_NEAR(norm_cdf(1.0), 0.8413447460685429, 1e-15);
    EXPECT_NEAR(norm_cdf(1.959963984540054), 0.975, 1e-15);
    EXPECT_NEAR(norm_cdf(-2.326347874040841), 0.01, 1e-15);
}

TEST(NormalDistribution, CdfIsSymmetric) {
    for (double x = -8.0; x <= 8.0; x += 0.25) {
        EXPECT_NEAR(norm_cdf(x) + norm_cdf(-x), 1.0, 1e-15) << "x=" << x;
    }
}

TEST(NormalDistribution, LowerTailKeepsRelativeAccuracy) {
    EXPECT_NEAR(norm_cdf(-10.0) / 7.6198530241605260e-24, 1.0, 1e-13);
    EXPECT_NEAR(norm_cdf(-37.0) / 5.7255712225239e-300, 1.0, 1e-10);
}

TEST(NormalDistribution, CdfIsMonotone) {
    double previous = 0.0;
    for (double x = -10.0; x <= 10.0; x += 0.01) {
        const double current = norm_cdf(x);
        EXPECT_GE(current, previous);
        previous = current;
    }
}

TEST(NormalDistribution, PdfMatchesClosedForm) {
    EXPECT_DOUBLE_EQ(norm_pdf(0.0), 0.3989422804014327);
    EXPECT_NEAR(norm_pdf(1.5), std::exp(-1.125) / std::sqrt(2.0 * M_PI), 1e-16);
    EXPECT_DOUBLE_EQ(norm_pdf(2.0), norm_pdf(-2.0));
}

TEST(NormalDistribution, HandlesInfinities) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_EQ(norm_cdf(inf), 1.0);
    EXPECT_EQ(norm_cdf(-inf), 0.0);
    EXPECT_EQ(norm_pdf(inf), 0.0);
    EXPECT_EQ(norm_pdf(-inf), 0.0);
}
