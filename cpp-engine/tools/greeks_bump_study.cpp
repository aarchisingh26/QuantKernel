#include <cstdio>
#include <string>

#include "quantkernel/quantkernel.hpp"

namespace {

struct Case {
    qk::Model model;
    qk::OptionInputs inputs;
};

}

int main() {
    const Case cases[] = {
        {qk::Model::BlackScholes,
         {.type = qk::OptionType::Call,
          .underlying = 100.0,
          .strike = 100.0,
          .volatility = 0.2,
          .time_to_expiry = 1.0,
          .domestic_rate = 0.03}},
        {qk::Model::GarmanKohlhagen,
         {.type = qk::OptionType::Call,
          .underlying = 1.39,
          .strike = 1.40,
          .volatility = 0.12,
          .time_to_expiry = 0.5,
          .domestic_rate = 0.03,
          .foreign_rate = 0.04}},
        {qk::Model::Black76,
         {.type = qk::OptionType::Put,
          .underlying = 72.5,
          .strike = 70.0,
          .volatility = 0.35,
          .time_to_expiry = 0.25,
          .domestic_rate = 0.045}},
    };
    const double relative_bumps[] = {1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8};

    std::printf("model,bump,greek,analytical,finite_difference,absolute_error,relative_error\n");
    for (const Case& c : cases) {
        const auto engine = qk::make_engine(c.model);
        const qk::Greeks analytical = engine->price(c.inputs).greeks;
        for (double h : relative_bumps) {
            const qk::BumpSizes bumps{
                .underlying_relative = h,
                .volatility = h,
                .rate = h,
                .time = h * 0.1,
            };
            const qk::FiniteDifferenceGreeks fd = qk::finite_difference_greeks(*engine, c.inputs, bumps);
            for (const auto& row : qk::compare_greeks(analytical, fd.greeks)) {
                std::printf("%s,%.0e,%s,%.17g,%.17g,%.3e,%.3e\n", std::string(engine->name()).c_str(), h,
                            std::string(row.greek).c_str(), row.analytical, row.numerical, row.absolute_error,
                            row.relative_error);
            }
        }
    }
    return 0;
}
