import math

from quantkernel_ref._d_terms import d1_d2, gamma_denominator_terms
from quantkernel_ref.normal import norm_cdf, norm_pdf
from quantkernel_ref.types import Greeks, OptionInputs, OptionType, PricingResult
from quantkernel_ref.validation import validate_option_inputs

MODEL_NAME = "Black-76"


def price(inputs: OptionInputs) -> PricingResult:
    validate_option_inputs(inputs, MODEL_NAME, allows_foreign_rate=False)
    f, k, sigma, t, r = (
        inputs.underlying,
        inputs.strike,
        inputs.volatility,
        inputs.time_to_expiry,
        inputs.domestic_rate,
    )
    discount = math.exp(-r * t)
    log_moneyness = math.log(f / k)
    d1, d2 = d1_d2(log_moneyness, sigma, t)
    pdf_d1 = norm_pdf(d1)
    gamma_factor, decay_factor = gamma_denominator_terms(pdf_d1, f, sigma, t, log_moneyness == 0.0)

    if inputs.option_type is OptionType.CALL:
        value = discount * (f * norm_cdf(d1) - k * norm_cdf(d2))
        delta = discount * norm_cdf(d1)
        intrinsic = max(f - k, 0.0)
    else:
        value = discount * (k * norm_cdf(-d2) - f * norm_cdf(-d1))
        delta = -discount * norm_cdf(-d1)
        intrinsic = max(k - f, 0.0)

    greeks = Greeks(
        delta=delta,
        gamma=discount * gamma_factor,
        vega=discount * f * pdf_d1 * math.sqrt(t),
        theta=r * value - discount * f * decay_factor,
        rho_domestic=-t * value,
    )
    return PricingResult(MODEL_NAME, value, intrinsic, value - intrinsic, greeks)


def put_call_parity_residual(call_price: float, put_price: float, inputs: OptionInputs) -> float:
    discount = math.exp(-inputs.domestic_rate * inputs.time_to_expiry)
    return (call_price - put_price) - discount * (inputs.underlying - inputs.strike)
