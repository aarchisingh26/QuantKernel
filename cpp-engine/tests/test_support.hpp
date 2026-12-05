#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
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

inline std::string model_test_name(Model model) {
    switch (model) {
        case Model::BlackScholes:
            return "BlackScholes";
        case Model::GarmanKohlhagen:
            return "GarmanKohlhagen";
        case Model::Black76:
            return "Black76";
    }
    return "Unknown";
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

using CsvRow = std::map<std::string, std::string>;

inline std::vector<std::string> split_csv_line(std::string line) {
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    return fields;
}

inline std::vector<CsvRow> read_csv(const std::string& file_name) {
    std::ifstream file(std::string(QK_TEST_DATA_DIR) + "/" + file_name);
    std::vector<CsvRow> rows;
    std::string line;
    if (!file || !std::getline(file, line)) {
        return rows;
    }
    const std::vector<std::string> header = split_csv_line(line);
    while (std::getline(file, line)) {
        const std::vector<std::string> fields = split_csv_line(line);
        if (fields.size() != header.size()) {
            continue;
        }
        CsvRow row;
        for (std::size_t i = 0; i < header.size(); ++i) {
            row[header[i]] = fields[i];
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

inline double number(const CsvRow& row, const std::string& column) {
    return std::strtod(row.at(column).c_str(), nullptr);
}

struct OptionReferenceRow {
    Model model{Model::BlackScholes};
    OptionInputs inputs{};
    double price{0.0};
    Greeks greeks{};
};

inline std::vector<OptionReferenceRow> load_option_reference(const std::string& file_name) {
    std::vector<OptionReferenceRow> out;
    for (const CsvRow& row : read_csv(file_name)) {
        OptionReferenceRow r;
        r.model = parse_model(row.at("model")).value();
        r.inputs = OptionInputs{
            .type = row.at("option_type") == "call" ? OptionType::Call : OptionType::Put,
            .underlying = number(row, "underlying"),
            .strike = number(row, "strike"),
            .volatility = number(row, "volatility"),
            .time_to_expiry = number(row, "time_to_expiry"),
            .domestic_rate = number(row, "domestic_rate"),
            .foreign_rate = number(row, "foreign_rate"),
        };
        r.price = number(row, "price");
        r.greeks = Greeks{
            .delta = number(row, "delta"),
            .gamma = number(row, "gamma"),
            .vega = number(row, "vega"),
            .theta = number(row, "theta"),
            .rho_domestic = number(row, "rho_domestic"),
            .rho_foreign = number(row, "rho_foreign"),
        };
        out.push_back(r);
    }
    return out;
}

inline std::string describe(const OptionInputs& in) {
    std::ostringstream out;
    out << to_string(in.type) << " S=" << in.underlying << " K=" << in.strike << " vol=" << in.volatility
        << " T=" << in.time_to_expiry << " rd=" << in.domestic_rate << " rf=" << in.foreign_rate;
    return out.str();
}

}
