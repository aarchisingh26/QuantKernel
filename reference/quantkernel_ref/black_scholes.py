import math

from quantkernel_ref._d_terms import d1_d2, gamma_denominator_terms
from quantkernel_ref.normal import norm_cdf, norm_pdf
from quantkernel_ref.types import Greeks, OptionInputs, OptionType, PricingResult
from quantkernel_ref.validation import validate_option_inputs

MODEL_NAME = "Black-Scholes"


def price(inputs: OptionInputs) -> PricingResult:
    validate_option_inputs(inputs, MODEL_NAME, allows_foreign_rate=False)
    s, k, sigma, t, r = (
        inputs.underlying,
        inputs.strike,
        inputs.volatility,
        inputs.time_to_expiry,
        inputs.domestic_rate,
    )
    discount = math.exp(-r * t)
    log_moneyness = math.log(s / k) + r * t
    d1, d2 = d1_d2(log_moneyness, sigma, t)
    pdf_d1 = norm_pdf(d1)
    gamma_factor, decay_factor = gamma_denominator_terms(pdf_d1, s, sigma, t, log_moneyness == 0.0)

    if inputs.option_type is OptionType.CALL:
        value = s * norm_cdf(d1) - k * discount * norm_cdf(d2)
        delta = norm_cdf(d1)
        theta = -s * decay_factor - r * k * discount * norm_cdf(d2)
        rho = k * t * discount * norm_cdf(d2)
        intrinsic = max(s - k, 0.0)
    else:
        value = k * discount * norm_cdf(-d2) - s * norm_cdf(-d1)
        delta = -norm_cdf(-d1)
        theta = -s * decay_factor + r * k * discount * norm_cdf(-d2)
        rho = -k * t * discount * norm_cdf(-d2)
        intrinsic = max(k - s, 0.0)

    greeks = Greeks(
        delta=delta,
        gamma=gamma_factor,
        vega=s * pdf_d1 * math.sqrt(t),
        theta=theta,
        rho_domestic=rho,
    )
    return PricingResult(MODEL_NAME, value, intrinsic, value - intrinsic, greeks)


def put_call_parity_residual(call_price: float, put_price: float, inputs: OptionInputs) -> float:
    discounted_strike = inputs.strike * math.exp(-inputs.domestic_rate * inputs.time_to_expiry)
    return (call_price - put_price) - (inputs.underlying - discounted_strike)
