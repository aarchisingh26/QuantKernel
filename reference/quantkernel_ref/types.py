from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class OptionType(Enum):
    CALL = "call"
    PUT = "put"

    @property
    def sign(self) -> float:
        return 1.0 if self is OptionType.CALL else -1.0


@dataclass(frozen=True, slots=True)
class OptionInputs:
    option_type: OptionType
    underlying: float
    strike: float
    volatility: float
    time_to_expiry: float
    domestic_rate: float
    foreign_rate: float = 0.0

    def with_changes(self, **changes: float | OptionType) -> OptionInputs:
        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho_domestic: float
    rho_foreign: float = 0.0


@dataclass(frozen=True, slots=True)
class PricingResult:
    model: str
    price: float
    intrinsic_value: float
    time_value: float
    greeks: Greeks
