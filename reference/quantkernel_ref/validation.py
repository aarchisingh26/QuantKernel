import math

from quantkernel_ref.types import OptionInputs


def require_finite(value: float, context: str, field: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{context}: {field} must be finite")


def require_positive(value: float, context: str, field: str) -> None:
    require_finite(value, context, field)
    if not value > 0.0:
        raise ValueError(f"{context}: {field} must be strictly positive")


def require_non_negative(value: float, context: str, field: str) -> None:
    require_finite(value, context, field)
    if value < 0.0:
        raise ValueError(f"{context}: {field} must be non-negative")


def validate_option_inputs(inputs: OptionInputs, model: str, allows_foreign_rate: bool) -> None:
    require_positive(inputs.underlying, model, "underlying")
    require_positive(inputs.strike, model, "strike")
    require_non_negative(inputs.volatility, model, "volatility")
    require_non_negative(inputs.time_to_expiry, model, "time_to_expiry")
    require_finite(inputs.domestic_rate, model, "domestic_rate")
    require_finite(inputs.foreign_rate, model, "foreign_rate")
    if not allows_foreign_rate and inputs.foreign_rate != 0.0:
        raise ValueError(f"{model}: foreign_rate must be zero for this model")
