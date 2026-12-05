#include "quantkernel/instruments/valuation.hpp"

#include "quantkernel/core/validation.hpp"
#include "quantkernel/models/black76.hpp"
#include "quantkernel/models/fx_forward.hpp"
#include "quantkernel/models/garman_kohlhagen.hpp"

namespace qk {

namespace {

void validate_pair(const CurrencyPair& pair, std::string_view context) {
    if (pair.base == pair.quote) {
        raise_validation_error(context, "pair", "two different currencies");
    }
}

}

void validate_position_spec(const PositionSpec& spec) {
    require_positive(spec.quantity, "PositionSpec", "quantity");
    require_positive(spec.contract_multiplier, "PositionSpec", "contract_multiplier");
}

PositionValuation value_position(const PricingResult& unit, const PositionSpec& spec) {
    validate_position_spec(spec);
    return scale_to_position(unit, sign(spec.direction) * spec.quantity, spec.contract_multiplier);
}

double notional_exposure(const PositionSpec& spec, double underlying_price) {
    validate_position_spec(spec);
    require_positive(underlying_price, "notional_exposure", "underlying_price");
    return sign(spec.direction) * spec.quantity * spec.contract_multiplier * underlying_price;
}

OptionInputs to_option_inputs(const FxOptionContract& contract, const FxMarketData& market) {
    validate_pair(contract.pair, garman_kohlhagen::kModelName);
    return OptionInputs{
        .type = contract.type,
        .underlying = market.spot,
        .strike = contract.strike,
        .volatility = market.volatility,
        .time_to_expiry = contract.time_to_expiry,
        .domestic_rate = market.domestic_rate,
        .foreign_rate = market.foreign_rate,
    };
}

OptionInputs to_option_inputs(const FuturesOptionContract& contract, const FuturesMarketData& market) {
    return OptionInputs{
        .type = contract.type,
        .underlying = market.futures_price,
        .strike = contract.strike,
        .volatility = market.volatility,
        .time_to_expiry = contract.time_to_expiry,
        .domestic_rate = market.discount_rate,
        .foreign_rate = 0.0,
    };
}

ContractValuation value_contract(const FxOptionContract& contract, const FxMarketData& market) {
    const PositionSpec spec{
        .direction = contract.direction,
        .quantity = contract.foreign_notional,
        .contract_multiplier = 1.0,
        .settlement_currency = contract.pair.domestic(),
    };
    validate_position_spec(spec);
    const PricingResult unit = garman_kohlhagen::price(to_option_inputs(contract, market));
    return ContractValuation{
        .model = garman_kohlhagen::kModelName,
        .settlement_currency = spec.settlement_currency,
        .unit = unit,
        .position = value_position(unit, spec),
    };
}

ContractValuation value_contract(const FuturesOptionContract& contract, const FuturesMarketData& market) {
    const PositionSpec spec{
        .direction = contract.direction,
        .quantity = contract.contracts,
        .contract_multiplier = contract.contract_multiplier,
        .settlement_currency = contract.settlement_currency,
    };
    validate_position_spec(spec);
    const PricingResult unit = black76::price(to_option_inputs(contract, market));
    return ContractValuation{
        .model = black76::kModelName,
        .settlement_currency = spec.settlement_currency,
        .unit = unit,
        .position = value_position(unit, spec),
    };
}

ForwardValuation value_contract(const FxForwardContract& contract, const FxMarketData& market) {
    validate_pair(contract.pair, "FX forward");
    require_positive(contract.foreign_notional, "FX forward", "foreign_notional");
    const fx_forward::ForwardInputs inputs{
        .spot = market.spot,
        .domestic_rate = market.domestic_rate,
        .foreign_rate = market.foreign_rate,
        .time_to_maturity = contract.time_to_maturity,
    };
    const double units = sign(contract.direction) * contract.foreign_notional;
    const double unit_value = fx_forward::long_forward_present_value(inputs, contract.contracted_rate, 1.0);
    return ForwardValuation{
        .settlement_currency = contract.pair.domestic(),
        .forward_rate = fx_forward::forward_rate(inputs),
        .unit_value = unit_value,
        .units = units,
        .total_value = fx_forward::long_forward_present_value(inputs, contract.contracted_rate, units),
    };
}

}
