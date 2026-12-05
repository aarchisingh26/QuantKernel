#pragma once

#include <cstdint>
#include <string_view>

#include "quantkernel/core/types.hpp"

namespace qk {

enum class Currency : std::uint8_t { CAD, USD, EUR, GBP, JPY };

constexpr std::string_view to_string(Currency currency) noexcept {
    switch (currency) {
        case Currency::CAD:
            return "CAD";
        case Currency::USD:
            return "USD";
        case Currency::EUR:
            return "EUR";
        case Currency::GBP:
            return "GBP";
        case Currency::JPY:
            return "JPY";
    }
    return "???";
}

enum class Direction : std::int8_t { Long = 1, Short = -1 };

constexpr double sign(Direction direction) noexcept {
    return direction == Direction::Long ? 1.0 : -1.0;
}

struct CurrencyPair {
    Currency base{Currency::USD};
    Currency quote{Currency::CAD};

    [[nodiscard]] constexpr Currency foreign() const noexcept { return base; }
    [[nodiscard]] constexpr Currency domestic() const noexcept { return quote; }
};

struct PositionSpec {
    Direction direction{Direction::Long};
    double quantity{0.0};
    double contract_multiplier{1.0};
    Currency settlement_currency{Currency::USD};
};

struct FxOptionContract {
    CurrencyPair pair{};
    OptionType type{OptionType::Call};
    double strike{0.0};
    double time_to_expiry{0.0};
    double foreign_notional{0.0};
    Direction direction{Direction::Long};
};

struct FuturesOptionContract {
    OptionType type{OptionType::Call};
    double strike{0.0};
    double time_to_expiry{0.0};
    double contracts{0.0};
    double contract_multiplier{0.0};
    Direction direction{Direction::Long};
    Currency settlement_currency{Currency::USD};
};

struct FxForwardContract {
    CurrencyPair pair{};
    double contracted_rate{0.0};
    double time_to_maturity{0.0};
    double foreign_notional{0.0};
    Direction direction{Direction::Long};
};

struct FxMarketData {
    double spot{0.0};
    double domestic_rate{0.0};
    double foreign_rate{0.0};
    double volatility{0.0};
};

struct FuturesMarketData {
    double futures_price{0.0};
    double discount_rate{0.0};
    double volatility{0.0};
};

}
