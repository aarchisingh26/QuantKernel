import math

from quantkernel_ref._d_terms import d1_d2, gamma_denominator_terms
from quantkernel_ref.normal import norm_cdf, norm_pdf
from quantkernel_ref.types import Greeks, OptionInputs, OptionType, PricingResult
from quantkernel_ref.validation import validate_option_inputs

MODEL_NAME = "Garman-Kohlhagen"


def price(inputs: OptionInputs) -> PricingResult:
    validate_option_inputs(inputs, MODEL_NAME, allows_foreign_rate=True)
    s, k, sigma, t = inputs.underlying, inputs.strike, inputs.volatility, inputs.time_to_expiry
    rd, rf = inputs.domestic_rate, inputs.foreign_rate
    domestic_discount = math.exp(-rd * t)
    foreign_discount = math.exp(-rf * t)
    log_moneyness = math.log(s / k) + (rd - rf) * t
    d1, d2 = d1_d2(log_moneyness, sigma, t)
    pdf_d1 = norm_pdf(d1)
    gamma_factor, decay_factor = gamma_denominator_terms(pdf_d1, s, sigma, t, log_moneyness == 0.0)

    decay = s * foreign_discount * decay_factor
    if inputs.option_type is OptionType.CALL:
        value = s * foreign_discount * norm_cdf(d1) - k * domestic_discount * norm_cdf(d2)
        delta = foreign_discount * norm_cdf(d1)
        theta = -decay + rf * s * foreign_discount * norm_cdf(d1) - rd * k * domestic_discount * norm_cdf(d2)
        rho_d = k * t * domestic_discount * norm_cdf(d2)
        rho_f = -s * t * foreign_discount * norm_cdf(d1)
        intrinsic = max(s - k, 0.0)
    else:
        value = k * domestic_discount * norm_cdf(-d2) - s * foreign_discount * norm_cdf(-d1)
        delta = -foreign_discount * norm_cdf(-d1)
        theta = -decay - rf * s * foreign_discount * norm_cdf(-d1) + rd * k * domestic_discount * norm_cdf(-d2)
        rho_d = -k * t * domestic_discount * norm_cdf(-d2)
        rho_f = s * t * foreign_discount * norm_cdf(-d1)
        intrinsic = max(k - s, 0.0)

    greeks = Greeks(
        delta=delta,
        gamma=foreign_discount * gamma_factor,
        vega=s * foreign_discount * pdf_d1 * math.sqrt(t),
        theta=theta,
        rho_domestic=rho_d,
        rho_foreign=rho_f,
    )
    return PricingResult(MODEL_NAME, value, intrinsic, value - intrinsic, greeks)


def put_call_parity_residual(call_price: float, put_price: float, inputs: OptionInputs) -> float:
    t = inputs.time_to_expiry
    forward_leg = inputs.underlying * math.exp(-inputs.foreign_rate * t)
    strike_leg = inputs.strike * math.exp(-inputs.domestic_rate * t)
    return (call_price - put_price) - (forward_leg - strike_leg)
