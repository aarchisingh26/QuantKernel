from __future__ import annotations

import math

import pytest

from quantkernel_ref import black76, black_scholes, garman_kohlhagen
from quantkernel_ref.conventions import scale_to_position
from quantkernel_ref.types import OptionInputs, OptionType

from conftest import PARITY, PRICERS, scenario_grid


def test_black_scholes_hull_example() -> None:
    call = OptionInputs(OptionType.CALL, 42.0, 40.0, 0.2, 0.5, 0.1)
    assert black_scholes.price(call).price == pytest.approx(4.7594, abs=5e-5)
    assert black_scholes.price(call.with_changes(option_type=OptionType.PUT)).price == pytest.approx(0.8086, abs=5e-5)


def test_black76_hull_example() -> None:
    put = OptionInputs(OptionType.PUT, 20.0, 20.0, 0.25, 4.0 / 12.0, 0.09)
    assert black76.price(put).price == pytest.approx(1.1166, abs=5e-5)


def test_put_call_parity(model: str) -> None:
    for inputs in scenario_grid(model):
        call = PRICERS[model](inputs.with_changes(option_type=OptionType.CALL)).price
        put = PRICERS[model](inputs.with_changes(option_type=OptionType.PUT)).price
        assert abs(PARITY[model](call, put, inputs)) <= 1e-11 * inputs.underlying


def test_no_arbitrage_bounds(model: str) -> None:
    for inputs in scenario_grid(model):
        t = inputs.time_to_expiry
        pv_strike = inputs.strike * math.exp(-inputs.domestic_rate * t)
        if model == "black76":
            pv_underlying = inputs.underlying * math.exp(-inputs.domestic_rate * t)
        else:
            pv_underlying = inputs.underlying * math.exp(-inputs.foreign_rate * t)
        value = PRICERS[model](inputs).price
        tol = 1e-12 * inputs.underlying
        if inputs.option_type is OptionType.CALL:
            assert max(pv_underlying - pv_strike, 0.0) - tol <= value <= pv_underlying + tol
        else:
            assert max(pv_strike - pv_underlying, 0.0) - tol <= value <= pv_strike + tol


def test_zero_volatility_is_discounted_forward_intrinsic(model: str) -> None:
    inputs = OptionInputs(OptionType.CALL, 100.0, 90.0, 0.0, 1.0, 0.03)
    result = PRICERS[model](inputs)
    expected = math.exp(-0.03) * 10.0 if model == "black76" else 100.0 - 90.0 * math.exp(-0.03)
    assert result.price == pytest.approx(expected, rel=1e-14)
    assert result.greeks.gamma == 0.0


def test_zero_expiry_is_intrinsic(model: str) -> None:
    inputs = OptionInputs(OptionType.PUT, 100.0, 110.0, 0.3, 0.0, 0.03)
    result = PRICERS[model](inputs)
    assert result.price == pytest.approx(10.0, abs=1e-14)
    assert result.intrinsic_value == 10.0
    assert result.time_value == pytest.approx(0.0, abs=1e-14)
    assert result.greeks.delta == -1.0
    assert result.greeks.vega == 0.0


def test_deep_in_and_out_of_the_money(model: str) -> None:
    itm = PRICERS[model](OptionInputs(OptionType.CALL, 100.0, 1.0, 0.2, 1.0, 0.02))
    otm = PRICERS[model](OptionInputs(OptionType.CALL, 100.0, 1000.0, 0.2, 1.0, 0.02))
    assert itm.greeks.delta == pytest.approx(1.0 if model != "black76" else math.exp(-0.02), rel=1e-12)
    assert 0.0 <= otm.price < 1e-12
    assert 0.0 <= otm.greeks.delta < 1e-12


def test_negative_rates_are_supported(model: str) -> None:
    inputs = OptionInputs(OptionType.CALL, 100.0, 100.0, 0.2, 1.0, -0.0075)
    call = PRICERS[model](inputs).price
    put = PRICERS[model](inputs.with_changes(option_type=OptionType.PUT)).price
    assert call > 0.0 and put > 0.0
    assert abs(PARITY[model](call, put, inputs)) < 1e-12


@pytest.mark.parametrize(
    "changes",
    [
        {"underlying": 0.0},
        {"underlying": -37.63},
        {"strike": 0.0},
        {"volatility": -0.01},
        {"time_to_expiry": -0.1},
        {"volatility": math.nan},
        {"domestic_rate": math.inf},
    ],
)
def test_rejects_invalid_inputs(model: str, changes: dict[str, float]) -> None:
    inputs = OptionInputs(OptionType.CALL, 100.0, 100.0, 0.2, 1.0, 0.02).with_changes(**changes)
    with pytest.raises(ValueError):
        PRICERS[model](inputs)


@pytest.mark.parametrize("model_name", ["black_scholes", "black76"])
def test_single_rate_models_reject_foreign_rate(model_name: str) -> None:
    with pytest.raises(ValueError):
        PRICERS[model_name](OptionInputs(OptionType.CALL, 100.0, 100.0, 0.2, 1.0, 0.02, 0.01))


def test_garman_kohlhagen_reduces_to_black_scholes() -> None:
    for inputs in scenario_grid("black_scholes"):
        assert garman_kohlhagen.price(inputs).price == pytest.approx(
            black_scholes.price(inputs).price, rel=1e-14, abs=1e-14
        )


def test_black76_equals_black_scholes_on_discounted_forward() -> None:
    for inputs in scenario_grid("black76"):
        spot = inputs.underlying * math.exp(-inputs.domestic_rate * inputs.time_to_expiry)
        expected = black_scholes.price(inputs.with_changes(underlying=spot)).price
        assert black76.price(inputs).price == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_usdcad_specification_example_position() -> None:
    inputs = OptionInputs(OptionType.CALL, 1.39, 1.40, 0.12, 0.5, 0.03, 0.04)
    unit = garman_kohlhagen.price(inputs)
    position = scale_to_position(unit, 100_000.0, 1.0)
    assert position.total_value == pytest.approx(unit.price * 100_000.0, rel=1e-15)
    assert unit.greeks.rho_foreign < 0.0 < unit.greeks.rho_domestic


def test_deep_itm_fx_call_can_have_negative_time_value() -> None:
    result = garman_kohlhagen.price(OptionInputs(OptionType.CALL, 1.39, 1.0, 0.12, 2.0, 0.03, 0.08))
    assert result.time_value < 0.0 < result.price


def test_black76_rho_is_minus_t_times_value() -> None:
    for inputs in scenario_grid("black76"):
        result = black76.price(inputs)
        assert result.greeks.rho_domestic == pytest.approx(-inputs.time_to_expiry * result.price, abs=1e-12)
