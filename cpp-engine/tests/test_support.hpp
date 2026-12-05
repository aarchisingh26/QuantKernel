#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "quantkernel/core/types.hpp"
#include "quantkernel/engine/pricing_engine.hpp"

namespace qk::test {

inline double scaled_tolerance(double reference, double relative, double absolute) {
    return std::max(absolute, relative * std::abs(reference));
}

inline double base_underlying(Model model) {
    switch (model) {
        case Model::BlackScholes:
            return 100.0;
        case Model::GarmanKohlhagen:
            return 1.39;
        case Model::Black76:
            return 72.5;
    }
    return 1.0;
}

inline std::vector<OptionInputs> scenario_grid(Model model) {
    std::vector<OptionInputs> grid;
    const double s = base_underlying(model);
    const bool fx = model == Model::GarmanKohlhagen;
    for (OptionType type : {OptionType::Call, OptionType::Put}) {
        for (double moneyness : {0.6, 0.85, 1.0, 1.15, 1.5}) {
            for (double vol : {0.08, 0.25, 0.7}) {
                for (double t : {0.05, 0.5, 2.0, 7.0}) {
                    for (double rd : {-0.01, 0.0, 0.045}) {
                        for (double rf : {-0.005, 0.02}) {
                            grid.push_back(OptionInputs{
                                .type = type,
                                .underlying = s,
                                .strike = s * moneyness,
                                .volatility = vol,
                                .time_to_expiry = t,
                                .domestic_rate = rd,
                                .foreign_rate = fx ? rf : 0.0,
                            });
                            if (!fx) {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    return grid;
}

inline OptionInputs with_type(OptionInputs inputs, OptionType type) {
    inputs.type = type;
    return inputs;
}

}
