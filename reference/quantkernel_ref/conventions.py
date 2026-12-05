import math
from dataclasses import dataclass
from enum import Enum

from quantkernel_ref.types import Greeks, PricingResult

CALENDAR_DAYS_PER_YEAR = 365.0
VOLATILITY_POINT = 0.01
BASIS_POINT = 1.0e-4


@dataclass(frozen=True, slots=True)
class ReportedGreeks:
    delta: float
    gamma: float
    vega_per_vol_point: float
    theta_per_calendar_day: float
    rho_domestic_per_bp: float
    rho_foreign_per_bp: float


def to_reporting_units(g: Greeks) -> ReportedGreeks:
    return ReportedGreeks(
        delta=g.delta,
        gamma=g.gamma,
        vega_per_vol_point=g.vega * VOLATILITY_POINT,
        theta_per_calendar_day=g.theta / CALENDAR_DAYS_PER_YEAR,
        rho_domestic_per_bp=g.rho_domestic * BASIS_POINT,
        rho_foreign_per_bp=g.rho_foreign * BASIS_POINT,
    )


class Direction(Enum):
    LONG = 1
    SHORT = -1


class Currency(Enum):
    CAD = "CAD"
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    JPY = "JPY"


@dataclass(frozen=True, slots=True)
class PositionSpec:
    direction: Direction
    quantity: float
    contract_multiplier: float
    settlement_currency: Currency

    def __post_init__(self) -> None:
        for name in ("quantity", "contract_multiplier"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"PositionSpec: {name} must be finite and strictly positive")

    @property
    def signed_units(self) -> float:
        return self.direction.value * self.quantity * self.contract_multiplier


@dataclass(frozen=True, slots=True)
class PositionValuation:
    units: float
    unit_price: float
    total_value: float
    greeks: Greeks
    settlement_currency: Currency | None = None


def scale_to_position(result: PricingResult, signed_quantity: float, contract_multiplier: float) -> PositionValuation:
    units = signed_quantity * contract_multiplier
    g = result.greeks
    return PositionValuation(
        units=units,
        unit_price=result.price,
        total_value=result.price * units,
        greeks=Greeks(
            delta=g.delta * units,
            gamma=g.gamma * units,
            vega=g.vega * units,
            theta=g.theta * units,
            rho_domestic=g.rho_domestic * units,
            rho_foreign=g.rho_foreign * units,
        ),
    )


def value_position(result: PricingResult, spec: PositionSpec) -> PositionValuation:
    scaled = scale_to_position(result, spec.direction.value * spec.quantity, spec.contract_multiplier)
    return PositionValuation(
        units=scaled.units,
        unit_price=scaled.unit_price,
        total_value=scaled.total_value,
        greeks=scaled.greeks,
        settlement_currency=spec.settlement_currency,
    )


def notional_exposure(spec: PositionSpec, underlying_price: float) -> float:
    if not math.isfinite(underlying_price) or underlying_price <= 0.0:
        raise ValueError("notional_exposure: underlying_price must be finite and strictly positive")
    return spec.signed_units * underlying_price
