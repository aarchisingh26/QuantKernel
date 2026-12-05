import math


def d1_d2(log_moneyness_forward: float, volatility: float, time_to_expiry: float) -> tuple[float, float]:
    stddev = volatility * math.sqrt(time_to_expiry)
    if stddev > 0.0:
        d1 = log_moneyness_forward / stddev + 0.5 * stddev
        return d1, d1 - stddev
    if log_moneyness_forward > 0.0:
        return math.inf, math.inf
    if log_moneyness_forward < 0.0:
        return -math.inf, -math.inf
    return 0.0, 0.0


def gamma_denominator_terms(
    pdf_d1: float, underlying: float, volatility: float, time_to_expiry: float, at_the_money: bool
) -> tuple[float, float]:
    stddev = volatility * math.sqrt(time_to_expiry)
    if stddev > 0.0:
        return pdf_d1 / (underlying * stddev), pdf_d1 * volatility / (2.0 * math.sqrt(time_to_expiry))
    gamma_factor = math.inf if at_the_money else 0.0
    decay_factor = math.inf if (at_the_money and time_to_expiry == 0.0 and volatility > 0.0) else 0.0
    return gamma_factor, decay_factor
