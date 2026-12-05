import math

import pytest

from quantkernel_ref import black76, garman_kohlhagen
from quantkernel_ref.conventions import (
    Currency,
    Direction,
    PositionSpec,
    notional_exposure,
    value_position,
)
from quantkernel_ref.types import OptionInputs, OptionType

USDCAD_CALL = OptionInputs(OptionType.CALL, 1.39, 1.40, 0.12, 0.5, 0.03, 0.04)
WTI_CALL = OptionInputs(OptionType.CALL, 72.5, 75.0, 0.35, 0.5, 0.045)


def test_long_fx_option_value_is_per_unit_times_foreign_notional() -> None:
    unit = garman_kohlhagen.price(USDCAD_CALL)
    position = value_position(unit, PositionSpec(Direction.LONG, 100_000.0, 1.0, Currency.CAD))
    assert position.units == 100_000.0
    assert position.total_value == pytest.approx(unit.price * 100_000.0, rel=1e-15)
    assert position.settlement_currency is Currency.CAD
    assert position.greeks.delta == pytest.approx(unit.greeks.delta * 100_000.0, rel=1e-15)


def test_short_position_mirrors_long_position() -> None:
    unit = garman_kohlhagen.price(USDCAD_CALL)
    long = value_position(unit, PositionSpec(Direction.LONG, 100_000.0, 1.0, Currency.CAD))
    short = value_position(unit, PositionSpec(Direction.SHORT, 100_000.0, 1.0, Currency.CAD))
    assert short.total_value == -long.total_value
    for field in ("delta", "gamma", "vega", "theta", "rho_domestic", "rho_foreign"):
        assert getattr(short.greeks, field) == -getattr(long.greeks, field)
    assert short.unit_price == long.unit_price


def test_futures_option_position_uses_contract_multiplier() -> None:
    unit = black76.price(WTI_CALL)
    position = value_position(unit, PositionSpec(Direction.LONG, 10.0, 1_000.0, Currency.USD))
    assert position.units == 10_000.0
    assert position.total_value == pytest.approx(unit.price * 10_000.0, rel=1e-15)
    assert position.settlement_currency is Currency.USD


def test_notional_exposure_is_not_market_value() -> None:
    spec = PositionSpec(Direction.LONG, 10.0, 1_000.0, Currency.USD)
    unit = black76.price(WTI_CALL)
    exposure = notional_exposure(spec, WTI_CALL.underlying)
    assert exposure == pytest.approx(725_000.0)
    assert value_position(unit, spec).total_value < exposure
    assert notional_exposure(PositionSpec(Direction.SHORT, 10.0, 1_000.0, Currency.USD), 72.5) == -exposure


@pytest.mark.parametrize(
    "quantity, multiplier", [(0.0, 1.0), (-5.0, 1.0), (1.0, 0.0), (math.nan, 1.0), (1.0, math.inf)]
)
def test_position_spec_rejects_invalid_sizes(quantity: float, multiplier: float) -> None:
    with pytest.raises(ValueError):
        PositionSpec(Direction.LONG, quantity, multiplier, Currency.CAD)


def test_notional_exposure_rejects_invalid_price() -> None:
    spec = PositionSpec(Direction.LONG, 1.0, 1.0, Currency.USD)
    with pytest.raises(ValueError):
        notional_exposure(spec, -1.0)
