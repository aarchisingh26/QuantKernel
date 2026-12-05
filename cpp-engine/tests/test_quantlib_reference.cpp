#include <gtest/gtest.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "quantkernel/engine/pricing_engine.hpp"
#include "test_support.hpp"

namespace {

struct ReferenceRow {
    std::string model;
    qk::OptionInputs inputs;
    double price{0.0};
    qk::Greeks greeks{};
};

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    return fields;
}

std::vector<ReferenceRow> load_reference() {
    std::ifstream file(std::string(QK_TEST_DATA_DIR) + "/quantlib_reference.csv");
    std::vector<ReferenceRow> rows;
    if (!file) {
        return rows;
    }
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        const auto f = split(line);
        if (f.size() != 15) {
            continue;
        }
        ReferenceRow row;
        row.model = f[0];
        row.inputs = qk::OptionInputs{
            .type = f[1] == "call" ? qk::OptionType::Call : qk::OptionType::Put,
            .underlying = std::stod(f[2]),
            .strike = std::stod(f[3]),
            .volatility = std::stod(f[4]),
            .time_to_expiry = std::stod(f[5]),
            .domestic_rate = std::stod(f[6]),
            .foreign_rate = std::stod(f[7]),
        };
        row.price = std::stod(f[8]);
        row.greeks = qk::Greeks{
            .delta = std::stod(f[9]),
            .gamma = std::stod(f[10]),
            .vega = std::stod(f[11]),
            .theta = std::stod(f[12]),
            .rho_domestic = std::stod(f[13]),
            .rho_foreign = std::stod(f[14]),
        };
        rows.push_back(row);
    }
    return rows;
}

}

TEST(QuantLibReference, PricesAndGreeksAgree) {
    const std::vector<ReferenceRow> rows = load_reference();
    ASSERT_EQ(rows.size(), 1080U) << "missing or truncated quantlib_reference.csv";

    constexpr double relative = 1e-10;
    for (const ReferenceRow& row : rows) {
        const auto model = qk::parse_model(row.model);
        ASSERT_TRUE(model.has_value()) << row.model;
        const qk::PricingResult ours = qk::make_engine(*model)->price(row.inputs);
        const double absolute = 1e-12 * row.inputs.underlying;
        const qk::Greeks& g = ours.greeks;
        const qk::Greeks& r = row.greeks;
        const std::string where = row.model + " " + qk::to_string(row.inputs.type).data() +
                                  " K=" + std::to_string(row.inputs.strike) +
                                  " vol=" + std::to_string(row.inputs.volatility) +
                                  " T=" + std::to_string(row.inputs.time_to_expiry) +
                                  " rd=" + std::to_string(row.inputs.domestic_rate);

        EXPECT_NEAR(ours.price, row.price, qk::test::scaled_tolerance(row.price, relative, absolute)) << where;
        EXPECT_NEAR(g.delta, r.delta, qk::test::scaled_tolerance(r.delta, relative, 1e-12)) << where;
        EXPECT_NEAR(g.gamma, r.gamma, qk::test::scaled_tolerance(r.gamma, relative, 1e-12)) << where;
        EXPECT_NEAR(g.vega, r.vega, qk::test::scaled_tolerance(r.vega, relative, absolute)) << where;
        EXPECT_NEAR(g.theta, r.theta, qk::test::scaled_tolerance(r.theta, relative, absolute)) << where;
        EXPECT_NEAR(g.rho_domestic, r.rho_domestic, qk::test::scaled_tolerance(r.rho_domestic, relative, absolute))
            << where;
        EXPECT_NEAR(g.rho_foreign, r.rho_foreign, qk::test::scaled_tolerance(r.rho_foreign, relative, absolute))
            << where;
    }
}
