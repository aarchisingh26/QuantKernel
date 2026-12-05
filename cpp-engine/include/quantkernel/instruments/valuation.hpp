#pragma once

#include <string_view>

#include "quantkernel/core/conventions.hpp"
#include "quantkernel/core/types.hpp"
#include "quantkernel/instruments/contracts.hpp"

namespace qk {

struct ContractValuation {
    std::string_view model;
    Currency settlement_currency{Currency::USD};
    PricingResult unit{};
    PositionValuation position{};
};

struct ForwardValuation {
    Currency settlement_currency{Currency::USD};
    double forward_rate{0.0};
    double unit_value{0.0};
    double units{0.0};
    double total_value{0.0};
};

void validate_position_spec(const PositionSpec& spec);

[[nodiscard]] PositionValuation value_position(const PricingResult& unit, const PositionSpec& spec);

[[nodiscard]] double notional_exposure(const PositionSpec& spec, double underlying_price);

[[nodiscard]] OptionInputs to_option_inputs(const FxOptionContract& contract, const FxMarketData& market);

[[nodiscard]] OptionInputs to_option_inputs(const FuturesOptionContract& contract, const FuturesMarketData& market);

[[nodiscard]] ContractValuation value_contract(const FxOptionContract& contract, const FxMarketData& market);

[[nodiscard]] ContractValuation value_contract(const FuturesOptionContract& contract,
                                               const FuturesMarketData& market);

[[nodiscard]] ForwardValuation value_contract(const FxForwardContract& contract, const FxMarketData& market);

}
