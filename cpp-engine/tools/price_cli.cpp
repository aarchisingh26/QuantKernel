#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "quantkernel/quantkernel.hpp"

namespace {

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    return fields;
}

double parse(const std::string& text) {
    return std::strtod(text.c_str(), nullptr);
}

}

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> f = split(line);
        if (f.size() != 8) {
            std::printf("error,malformed,expected 8 fields\n");
            continue;
        }
        const auto model = qk::parse_model(f[0]);
        if (!model) {
            std::printf("error,model,unknown model\n");
            continue;
        }
        const qk::OptionInputs inputs{
            .type = f[1] == "call" ? qk::OptionType::Call : qk::OptionType::Put,
            .underlying = parse(f[2]),
            .strike = parse(f[3]),
            .volatility = parse(f[4]),
            .time_to_expiry = parse(f[5]),
            .domestic_rate = parse(f[6]),
            .foreign_rate = parse(f[7]),
        };
        try {
            const qk::PricingResult r = qk::make_engine(*model)->price(inputs);
            const qk::Greeks& g = r.greeks;
            std::printf("ok,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", r.price, r.intrinsic_value,
                        r.time_value, g.delta, g.gamma, g.vega, g.theta, g.rho_domestic, g.rho_foreign);
        } catch (const qk::ValidationError& error) {
            std::printf("error,%s,%s\n", error.field().c_str(), error.requirement().c_str());
        }
    }
    return 0;
}
