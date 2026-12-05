from __future__ import annotations

import itertools
import math

import pytest

from quantkernel_ref.types import OptionInputs, OptionType

from conftest import PRICERS, UNDERLYINGS

BOUNDARY_VOLS = (0.0, 1e-12, 1e-6, 0.2, 5.0)
BOUNDARY_TIMES = (0.0, 1e-12, 1.0 / 365.0, 1.0, 50.0)
BOUNDARY_MONEYNESS = (1e-6, 0.5, 1.0, 2.0, 1e6)
BOUNDARY_RATES = (-0.05, 0.0, 0.25)
SMOOTH_FIELDS = ("delta", "vega", "rho_domestic", "rho_foreign")


def _boundary_inputs(model: str):
    s = UNDERLYINGS[model]
    foreign = BOUNDARY_RATES if model == "garman_kohlhagen" else (0.0,)
    for option_type, vol, t, m, rd, rf in itertools.product(
        OptionType, BOUNDARY_VOLS, BOUNDARY_TIMES, BOUNDARY_MONEYNESS, BOUNDARY_RATES, foreign
    ):
        yield OptionInputs(option_type, s, s * m, vol, t, rd, rf)


def test_no_nan_and_finite_prices_on_boundary_grid(model: str) -> None:
    checked = 0
    for inputs in _boundary_inputs(model):
        result = PRICERS[model](inputs)
        assert math.isfinite(result.price), inputs
        assert math.isfinite(result.intrinsic_value) and math.isfinite(result.time_value), inputs
        assert result.price >= 0.0, inputs
        for field in SMOOTH_FIELDS:
            assert math.isfinite(getattr(result.greeks, field)), (field, inputs)
        assert not math.isnan(result.greeks.gamma), inputs
        assert not math.isnan(result.greeks.theta), inputs
        checked += 1
    assert checked >= 750


@pytest.mark.parametrize("vol, t", [(0.0, 1.0), (0.3, 0.0)])
def test_infinite_gamma_only_occurs_exactly_at_the_forward(model: str, vol: float, t: float) -> None:
    s = UNDERLYINGS[model]
    at_forward = OptionInputs(OptionType.CALL, s, s, vol, t, 0.0)
    off_forward = OptionInputs(OptionType.CALL, s, s * 1.01, vol, t, 0.0)
    assert math.isinf(PRICERS[model](at_forward).greeks.gamma)
    assert PRICERS[model](off_forward).greeks.gamma == 0.0
    assert math.isfinite(PRICERS[model](at_forward).price)


def test_price_converges_continuously_to_degenerate_limit(model: str) -> None:
    s = UNDERLYINGS[model]
    base = OptionInputs(OptionType.PUT, s, s * 1.1, 0.0, 1.0, 0.02)
    limit = PRICERS[model](base).price
    for vol in (1e-3, 1e-5, 1e-7):
        assert PRICERS[model](base.with_changes(volatility=vol)).price == pytest.approx(limit, rel=1e-6)
