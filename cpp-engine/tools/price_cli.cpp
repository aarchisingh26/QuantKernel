#include <cstdint>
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

void monte_carlo_line(const std::vector<std::string>& f) {
    if (f.size() != 12) {
        std::printf("error,malformed,expected 12 fields\n");
        return;
    }
    const auto model = qk::parse_model(f[1]);
    if (!model) {
        std::printf("error,model,unknown model\n");
        return;
    }
    const qk::OptionInputs inputs{
        .type = f[2] == "call" ? qk::OptionType::Call : qk::OptionType::Put,
        .underlying = parse(f[3]),
        .strike = parse(f[4]),
        .volatility = parse(f[5]),
        .time_to_expiry = parse(f[6]),
        .domestic_rate = parse(f[7]),
        .foreign_rate = parse(f[8]),
    };
    const qk::MonteCarloSettings settings{
        .paths = std::strtoull(f[9].c_str(), nullptr, 10),
        .time_steps = static_cast<std::uint32_t>(std::strtoul(f[10].c_str(), nullptr, 10)),
        .seed = std::strtoull(f[11].c_str(), nullptr, 10),
        .confidence_level = 0.95,
    };
    try {
        const qk::MonteCarloResult r = qk::monte_carlo_price(*model, inputs, settings);
        std::printf("ok,%.17g,%.17g,%.17g,%.17g,%llu\n", r.price, r.standard_error, r.confidence_lower,
                    r.confidence_upper, static_cast<unsigned long long>(r.observations));
    } catch (const qk::ValidationError& error) {
        std::printf("error,%s,%s\n", error.field().c_str(), error.requirement().c_str());
    }
}

void solve_line(const std::vector<std::string>& f) {
    if (f.size() != 10) {
        std::printf("error,malformed,expected 10 fields\n");
        return;
    }
    const auto model = qk::parse_model(f[1]);
    if (!model) {
        std::printf("error,model,unknown model\n");
        return;
    }
    const qk::OptionInputs inputs{
        .type = f[2] == "call" ? qk::OptionType::Call : qk::OptionType::Put,
        .underlying = parse(f[4]),
        .strike = parse(f[5]),
        .volatility = 0.0,
        .time_to_expiry = parse(f[6]),
        .domestic_rate = parse(f[7]),
        .foreign_rate = parse(f[8]),
    };
    const qk::SolverMethod method = f[9] == "bisection" ? qk::SolverMethod::Bisection : qk::SolverMethod::Newton;
    try {
        const auto engine = qk::make_engine(*model);
        const qk::ImpliedVolatilityResult r = qk::implied_volatility(*engine, parse(f[3]), inputs, method);
        std::printf("ok,%s,%.17g,%d,%d\n", std::string(qk::to_string(r.status)).c_str(), r.volatility, r.iterations,
                    r.bisection_steps);
    } catch (const qk::ValidationError& error) {
        std::printf("error,%s,%s\n", error.field().c_str(), error.requirement().c_str());
    }
}

}

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> f = split(line);
        if (!f.empty() && f[0] == "iv") {
            solve_line(f);
            continue;
        }
        if (!f.empty() && f[0] == "mc") {
            monte_carlo_line(f);
            continue;
        }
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
