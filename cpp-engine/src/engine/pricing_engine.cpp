#include "quantkernel/engine/pricing_engine.hpp"

#include <stdexcept>

#include "quantkernel/models/black76.hpp"
#include "quantkernel/models/black_scholes.hpp"
#include "quantkernel/models/garman_kohlhagen.hpp"

namespace qk {

double carry_yield(Model model, const OptionInputs& inputs) noexcept {
    switch (model) {
        case Model::BlackScholes:
            return 0.0;
        case Model::GarmanKohlhagen:
            return inputs.foreign_rate;
        case Model::Black76:
            return inputs.domestic_rate;
    }
    return 0.0;
}

PricingResult BlackScholesEngine::price(const OptionInputs& inputs) const {
    return black_scholes::price(inputs);
}

std::string_view BlackScholesEngine::name() const noexcept {
    return black_scholes::kModelName;
}

double BlackScholesEngine::put_call_parity_residual(double call_price, double put_price,
                                                    const OptionInputs& inputs) const {
    return black_scholes::put_call_parity_residual(call_price, put_price, inputs);
}

PricingResult GarmanKohlhagenEngine::price(const OptionInputs& inputs) const {
    return garman_kohlhagen::price(inputs);
}

std::string_view GarmanKohlhagenEngine::name() const noexcept {
    return garman_kohlhagen::kModelName;
}

double GarmanKohlhagenEngine::put_call_parity_residual(double call_price, double put_price,
                                                       const OptionInputs& inputs) const {
    return garman_kohlhagen::put_call_parity_residual(call_price, put_price, inputs);
}

PricingResult Black76Engine::price(const OptionInputs& inputs) const {
    return black76::price(inputs);
}

std::string_view Black76Engine::name() const noexcept {
    return black76::kModelName;
}

double Black76Engine::put_call_parity_residual(double call_price, double put_price,
                                               const OptionInputs& inputs) const {
    return black76::put_call_parity_residual(call_price, put_price, inputs);
}

std::unique_ptr<PricingEngine> make_engine(Model model) {
    switch (model) {
        case Model::BlackScholes:
            return std::make_unique<BlackScholesEngine>();
        case Model::GarmanKohlhagen:
            return std::make_unique<GarmanKohlhagenEngine>();
        case Model::Black76:
            return std::make_unique<Black76Engine>();
    }
    throw std::invalid_argument("make_engine: unknown model");
}

std::optional<Model> parse_model(std::string_view name) noexcept {
    if (name == "black_scholes" || name == black_scholes::kModelName) {
        return Model::BlackScholes;
    }
    if (name == "garman_kohlhagen" || name == garman_kohlhagen::kModelName) {
        return Model::GarmanKohlhagen;
    }
    if (name == "black76" || name == black76::kModelName) {
        return Model::Black76;
    }
    return std::nullopt;
}

}
