from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from quantkernel_ref.types import Greeks, OptionInputs, PricingResult

Pricer = Callable[[OptionInputs], PricingResult]


class DifferenceScheme(Enum):
    CENTRAL = "central"
    FORWARD_ONE_SIDED = "forward_one_sided"


@dataclass(frozen=True, slots=True)
class BumpSizes:
    underlying_relative: float = 1.0e-4
    volatility: float = 1.0e-4
    rate: float = 1.0e-4
    time: float = 1.0e-5

    def validate(self) -> None:
        if not 0.0 < self.underlying_relative < 1.0:
            raise ValueError("underlying_relative must lie in (0, 1)")
        if min(self.volatility, self.rate, self.time) <= 0.0:
            raise ValueError("bump sizes must be strictly positive")


@dataclass(frozen=True, slots=True)
class FiniteDifferenceGreeks:
    greeks: Greeks
    vega_scheme: DifferenceScheme
    theta_scheme: DifferenceScheme


def _first_derivative(
    value_at: Callable[[float], float], x: float, h: float, central_allowed: bool
) -> tuple[float, DifferenceScheme]:
    if central_allowed:
        return (value_at(x + h) - value_at(x - h)) / (2.0 * h), DifferenceScheme.CENTRAL
    f0, f1, f2 = value_at(x), value_at(x + h), value_at(x + 2.0 * h)
    return (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h), DifferenceScheme.FORWARD_ONE_SIDED


def finite_difference_greeks(
    pricer: Pricer,
    inputs: OptionInputs,
    bumps: BumpSizes | None = None,
    uses_foreign_rate: bool = False,
) -> FiniteDifferenceGreeks:
    bumps = bumps or BumpSizes()
    bumps.validate()

    def value(**changes: float) -> float:
        return pricer(inputs.with_changes(**changes)).price

    base = pricer(inputs).price
    h_s = bumps.underlying_relative * inputs.underlying
    up = value(underlying=inputs.underlying + h_s)
    down = value(underlying=inputs.underlying - h_s)

    vega, vega_scheme = _first_derivative(
        lambda v: value(volatility=v),
        inputs.volatility,
        bumps.volatility,
        inputs.volatility - bumps.volatility >= 0.0,
    )
    d_value_d_expiry, theta_scheme = _first_derivative(
        lambda t: value(time_to_expiry=t),
        inputs.time_to_expiry,
        bumps.time,
        inputs.time_to_expiry - bumps.time >= 0.0,
    )
    rho_d, _ = _first_derivative(lambda r: value(domestic_rate=r), inputs.domestic_rate, bumps.rate, True)
    rho_f = 0.0
    if uses_foreign_rate:
        rho_f, _ = _first_derivative(lambda r: value(foreign_rate=r), inputs.foreign_rate, bumps.rate, True)

    greeks = Greeks(
        delta=(up - down) / (2.0 * h_s),
        gamma=(up - 2.0 * base + down) / (h_s * h_s),
        vega=vega,
        theta=-d_value_d_expiry,
        rho_domestic=rho_d,
        rho_foreign=rho_f,
    )
    return FiniteDifferenceGreeks(greeks, vega_scheme, theta_scheme)
