#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "quantkernel/engine/pricing_engine.hpp"
#include "quantkernel/math/normal.hpp"
#include "quantkernel/models/fx_forward.hpp"
#include "test_support.hpp"

namespace {

constexpr double kRelative = 1e-12;
constexpr double kAbsolutePerUnderlying = 1e-14;

}

TEST(HighPrecisionReference, OptionPricesAndGreeksMatch50DigitValues) {
    const std::vector<qk::test::OptionReferenceRow> rows =
        qk::test::load_option_reference("high_precision_options.csv");
    ASSERT_EQ(rows.size(), 240U);
    using qk::test::scaled_tolerance;
    for (const auto& row : rows) {
        const qk::PricingResult ours = qk::make_engine(row.model)->price(row.inputs);
        const double absolute = kAbsolutePerUnderlying * row.inputs.underlying;
        const qk::Greeks& g = ours.greeks;
        const qk::Greeks& r = row.greeks;
        const std::string where = qk::test::describe(row.inputs);
        EXPECT_NEAR(ours.price, row.price, scaled_tolerance(row.price, kRelative, absolute)) << where;
        EXPECT_NEAR(g.delta, r.delta, scaled_tolerance(r.delta, kRelative, absolute)) << where;
        EXPECT_NEAR(g.gamma, r.gamma, scaled_tolerance(r.gamma, kRelative, absolute)) << where;
        EXPECT_NEAR(g.vega, r.vega, scaled_tolerance(r.vega, kRelative, absolute)) << where;
        EXPECT_NEAR(g.theta, r.theta, scaled_tolerance(r.theta, kRelative, absolute)) << where;
        EXPECT_NEAR(g.rho_domestic, r.rho_domestic, scaled_tolerance(r.rho_domestic, kRelative, absolute)) << where;
        EXPECT_NEAR(g.rho_foreign, r.rho_foreign, scaled_tolerance(r.rho_foreign, kRelative, absolute)) << where;
    }
}

TEST(HighPrecisionReference, FxForwardsMatch50DigitValues) {
    const auto rows = qk::test::read_csv("high_precision_forwards.csv");
    ASSERT_EQ(rows.size(), 4U);
    using qk::test::number;
    for (const auto& row : rows) {
        const qk::fx_forward::ForwardInputs in{
            .spot = number(row, "spot"),
            .domestic_rate = number(row, "domestic_rate"),
            .foreign_rate = number(row, "foreign_rate"),
            .time_to_maturity = number(row, "time_to_maturity"),
        };
        const double expected_forward = number(row, "forward_rate");
        const double expected_pv = number(row, "long_present_value");
        const double notional = number(row, "foreign_notional");
        EXPECT_NEAR(qk::fx_forward::forward_rate(in), expected_forward, 1e-14 * expected_forward);
        EXPECT_NEAR(qk::fx_forward::long_forward_present_value(in, number(row, "contracted_rate"), notional),
                    expected_pv, 1e-13 * notional * in.spot);
    }
}

TEST(HighPrecisionReference, NormalDistributionMatches50DigitValues) {
    const auto rows = qk::test::read_csv("high_precision_normal.csv");
    ASSERT_EQ(rows.size(), 11U);
    using qk::test::number;
    for (const auto& row : rows) {
        const double x = number(row, "x");
        const double cdf = number(row, "cdf");
        const double pdf = number(row, "pdf");
        if (cdf > 1e-300) {
            EXPECT_NEAR(qk::math::norm_cdf(x), cdf, 1e-13 * cdf) << "x=" << x;
        } else {
            EXPECT_NEAR(qk::math::norm_cdf(x), cdf, 1e-320) << "x=" << x;
        }
        if (pdf > 1e-300) {
            EXPECT_NEAR(qk::math::norm_pdf(x), pdf, 1e-13 * pdf) << "x=" << x;
        }
    }
}
