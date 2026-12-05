#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "quantkernel/engine/pricing_engine.hpp"
#include "test_support.hpp"

TEST(QuantLibReference, PricesAndGreeksAgree) {
    const std::vector<qk::test::OptionReferenceRow> rows = qk::test::load_option_reference("quantlib_reference.csv");
    ASSERT_EQ(rows.size(), 1080U) << "missing or truncated quantlib_reference.csv";

    constexpr double relative = 1e-10;
    for (const auto& row : rows) {
        const qk::PricingResult ours = qk::make_engine(row.model)->price(row.inputs);
        const double absolute = 1e-12 * row.inputs.underlying;
        const qk::Greeks& g = ours.greeks;
        const qk::Greeks& r = row.greeks;
        const std::string where = qk::test::describe(row.inputs);
        using qk::test::scaled_tolerance;

        EXPECT_NEAR(ours.price, row.price, scaled_tolerance(row.price, relative, absolute)) << where;
        EXPECT_NEAR(g.delta, r.delta, scaled_tolerance(r.delta, relative, 1e-12)) << where;
        EXPECT_NEAR(g.gamma, r.gamma, scaled_tolerance(r.gamma, relative, 1e-12)) << where;
        EXPECT_NEAR(g.vega, r.vega, scaled_tolerance(r.vega, relative, absolute)) << where;
        EXPECT_NEAR(g.theta, r.theta, scaled_tolerance(r.theta, relative, absolute)) << where;
        EXPECT_NEAR(g.rho_domestic, r.rho_domestic, scaled_tolerance(r.rho_domestic, relative, absolute)) << where;
        EXPECT_NEAR(g.rho_foreign, r.rho_foreign, scaled_tolerance(r.rho_foreign, relative, absolute)) << where;
    }
}
