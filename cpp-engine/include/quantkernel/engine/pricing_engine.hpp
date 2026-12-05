#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

#include "quantkernel/core/types.hpp"

namespace qk {

enum class Model : std::uint8_t { BlackScholes, GarmanKohlhagen, Black76 };

[[nodiscard]] double carry_yield(Model model, const OptionInputs& inputs) noexcept;

class PricingEngine {
public:
    PricingEngine() = default;
    PricingEngine(const PricingEngine&) = delete;
    PricingEngine& operator=(const PricingEngine&) = delete;
    PricingEngine(PricingEngine&&) = delete;
    PricingEngine& operator=(PricingEngine&&) = delete;
    virtual ~PricingEngine() = default;

    [[nodiscard]] virtual PricingResult price(const OptionInputs& inputs) const = 0;
    [[nodiscard]] virtual Model model() const noexcept = 0;
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual bool uses_foreign_rate() const noexcept = 0;
    [[nodiscard]] virtual double put_call_parity_residual(double call_price, double put_price,
                                                          const OptionInputs& inputs) const = 0;
};

class BlackScholesEngine final : public PricingEngine {
public:
    [[nodiscard]] PricingResult price(const OptionInputs& inputs) const override;
    [[nodiscard]] Model model() const noexcept override { return Model::BlackScholes; }
    [[nodiscard]] std::string_view name() const noexcept override;
    [[nodiscard]] bool uses_foreign_rate() const noexcept override { return false; }
    [[nodiscard]] double put_call_parity_residual(double call_price, double put_price,
                                                  const OptionInputs& inputs) const override;
};

class GarmanKohlhagenEngine final : public PricingEngine {
public:
    [[nodiscard]] PricingResult price(const OptionInputs& inputs) const override;
    [[nodiscard]] Model model() const noexcept override { return Model::GarmanKohlhagen; }
    [[nodiscard]] std::string_view name() const noexcept override;
    [[nodiscard]] bool uses_foreign_rate() const noexcept override { return true; }
    [[nodiscard]] double put_call_parity_residual(double call_price, double put_price,
                                                  const OptionInputs& inputs) const override;
};

class Black76Engine final : public PricingEngine {
public:
    [[nodiscard]] PricingResult price(const OptionInputs& inputs) const override;
    [[nodiscard]] Model model() const noexcept override { return Model::Black76; }
    [[nodiscard]] std::string_view name() const noexcept override;
    [[nodiscard]] bool uses_foreign_rate() const noexcept override { return false; }
    [[nodiscard]] double put_call_parity_residual(double call_price, double put_price,
                                                  const OptionInputs& inputs) const override;
};

[[nodiscard]] std::unique_ptr<PricingEngine> make_engine(Model model);

[[nodiscard]] std::optional<Model> parse_model(std::string_view name) noexcept;

}
