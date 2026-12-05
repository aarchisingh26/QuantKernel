import math

from quantkernel_ref.validation import require_finite, require_non_negative, require_positive

CONTEXT = "FX forward"


def _validate(spot: float, domestic_rate: float, foreign_rate: float, time_to_maturity: float) -> None:
    require_positive(spot, CONTEXT, "spot")
    require_finite(domestic_rate, CONTEXT, "domestic_rate")
    require_finite(foreign_rate, CONTEXT, "foreign_rate")
    require_non_negative(time_to_maturity, CONTEXT, "time_to_maturity")


def forward_rate(spot: float, domestic_rate: float, foreign_rate: float, time_to_maturity: float) -> float:
    _validate(spot, domestic_rate, foreign_rate, time_to_maturity)
    return spot * math.exp((domestic_rate - foreign_rate) * time_to_maturity)


def long_forward_present_value(
    spot: float,
    domestic_rate: float,
    foreign_rate: float,
    time_to_maturity: float,
    contracted_rate: float,
    foreign_notional: float,
) -> float:
    require_positive(contracted_rate, CONTEXT, "contracted_rate")
    require_finite(foreign_notional, CONTEXT, "foreign_notional")
    fwd = forward_rate(spot, domestic_rate, foreign_rate, time_to_maturity)
    return foreign_notional * (fwd - contracted_rate) * math.exp(-domestic_rate * time_to_maturity)
