from __future__ import annotations

import math

import pytest

from quantkernel_ref import black_scholes, garman_kohlhagen
from quantkernel_ref.conventions import to_reporting_units
from quantkernel_ref.finite_difference import BumpSizes, DifferenceScheme, finite_difference_greeks
from quantkernel_ref.types import Greeks, OptionInputs, OptionType

from conftest import PRICERS, scenario_grid

GREEK_FIELDS = ("delta", "gamma", "vega", "theta", "rho_domestic", "rho_foreign")
VALIDATION_BUMPS = BumpSizes(underlying_relative=1e-4, volatility=1e-5, rate=1e-5, time=1e-5)


def test_analytical_greeks_match_central_differences(model: str) -> None:
    for inputs in scenario_grid(model):
        analytical = PRICERS[model](inputs).greeks
        fd = finite_difference_greeks(
            PRICERS[model], inputs, VALIDATION_BUMPS, uses_foreign_rate=model == "garman_kohlhagen"
        )
        assert fd.vega_scheme is DifferenceScheme.CENTRAL
        assert fd.theta_scheme is DifferenceScheme.CENTRAL
        for field in GREEK_FIELDS:
            a, n = getattr(analytical, field), getattr(fd.greeks, field)
            assert abs(a - n) <= max(1e-7, 1e-5 * abs(a)), (field, inputs, a, n)


def test_one_sided_vega_near_zero_volatility() -> None:
    inputs = OptionInputs(OptionType.CALL, 100.0, 100.0, 5e-5, 1.0, 0.0)
    fd = finite_difference_greeks(black_scholes.price, inputs)
    assert fd.vega_scheme is DifferenceScheme.FORWARD_ONE_SIDED
    assert fd.greeks.vega == pytest.approx(black_scholes.price(inputs).greeks.vega, abs=1e-6)


def test_one_sided_theta_near_expiry() -> None:
    inputs = OptionInputs(OptionType.CALL, 100.0, 80.0, 0.2, 5e-6, 0.05)
    fd = finite_difference_greeks(black_scholes.price, inputs)
    assert fd.theta_scheme is DifferenceScheme.FORWARD_ONE_SIDED
    analytical = black_scholes.price(inputs).greeks.theta
    assert analytical == pytest.approx(-0.05 * 80.0 * math.exp(-0.05 * 5e-6), abs=1e-9)
    assert fd.greeks.theta == pytest.approx(analytical, abs=1e-6)


@pytest.mark.parametrize("field", ["delta", "vega", "rho_domestic", "rho_foreign"])
def test_central_difference_error_is_second_order(field: str) -> None:
    inputs = OptionInputs(OptionType.CALL, 1.39, 1.40, 0.12, 0.5, 0.03, 0.04)
    exact = getattr(garman_kohlhagen.price(inputs).greeks, field)

    def error(h: float) -> float:
        bumps = BumpSizes(underlying_relative=h, volatility=h, rate=h, time=1e-5)
        fd = finite_difference_greeks(garman_kohlhagen.price, inputs, bumps, uses_foreign_rate=True)
        return abs(getattr(fd.greeks, field) - exact)

    assert 50.0 < error(1e-2) / error(1e-3) < 200.0


@pytest.mark.parametrize(
    "bumps",
    [BumpSizes(underlying_relative=0.0), BumpSizes(underlying_relative=1.5), BumpSizes(volatility=-1e-4)],
)
def test_rejects_invalid_bumps(bumps: BumpSizes) -> None:
    inputs = OptionInputs(OptionType.CALL, 100.0, 100.0, 0.2, 1.0, 0.01)
    with pytest.raises(ValueError):
        finite_difference_greeks(black_scholes.price, inputs, bumps)


def test_reporting_units() -> None:
    reported = to_reporting_units(Greeks(0.5, 0.02, 12.0, -3.65, 20.0, -25.0))
    assert reported.vega_per_vol_point == pytest.approx(0.12)
    assert reported.theta_per_calendar_day == pytest.approx(-0.01)
    assert reported.rho_domestic_per_bp == pytest.approx(0.002)
    assert reported.rho_foreign_per_bp == pytest.approx(-0.0025)


def test_vega_per_point_approximates_one_point_reprice() -> None:
    inputs = OptionInputs(OptionType.CALL, 1.39, 1.40, 0.12, 0.5, 0.03, 0.04)
    base = garman_kohlhagen.price(inputs)
    bumped = garman_kohlhagen.price(inputs.with_changes(volatility=0.13))
    assert to_reporting_units(base.greeks).vega_per_vol_point == pytest.approx(bumped.price - base.price, abs=1e-5)
