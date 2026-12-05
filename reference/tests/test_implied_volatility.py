from __future__ import annotations

import itertools
import math

import pytest
import QuantLib as ql

from quantkernel_ref.implied_volatility import (
    MODELS,
    ImpliedVolatilityError,
    IVStatus,
    SolverMethod,
    SolverSettings,
    carry_yield,
    implied_volatility,
    no_arbitrage_bounds,
)
from quantkernel_ref.types import OptionInputs, OptionType

from conftest import UNDERLYINGS

SETTINGS = SolverSettings()
VOLS = (0.01, 0.05, 0.2, 0.5, 1.0, 3.0)
MONEYNESS = (0.5, 0.8, 1.0, 1.25, 2.0)
EXPIRIES = (1.0 / 365.0, 0.25, 1.0, 5.0)


def _inputs(model: str, option_type: OptionType, vol: float, moneyness: float, t: float) -> OptionInputs:
    s = UNDERLYINGS[model]
    rf = 0.04 if model == "garman_kohlhagen" else 0.0
    return OptionInputs(option_type, s, s * moneyness, vol, t, 0.03, rf)


def _price(model: str, inputs: OptionInputs):
    return MODELS[model][0](inputs)


def _identifiable(vega: float) -> bool:
    return vega > 0.0 and SETTINGS.price_tolerance / vega <= SETTINGS.max_volatility_uncertainty


ROUND_TRIP_CASES = list(itertools.product(UNDERLYINGS, OptionType, VOLS, MONEYNESS, EXPIRIES))


@pytest.mark.parametrize("method", list(SolverMethod), ids=lambda m: m.value)
def test_round_trip_recovers_volatility_whenever_identifiable(method: SolverMethod) -> None:
    identifiable = 0
    for model, option_type, vol, moneyness, t in ROUND_TRIP_CASES:
        inputs = _inputs(model, option_type, vol, moneyness, t)
        reference = _price(model, inputs)
        result = implied_volatility(model, reference.price, inputs, method)
        where = (model, option_type, vol, moneyness, t)
        if _identifiable(reference.greeks.vega):
            identifiable += 1
            assert result.status is IVStatus.CONVERGED, where
            assert abs(result.volatility - vol) <= SETTINGS.max_volatility_uncertainty, where
            assert abs(result.price_error) <= SETTINGS.price_tolerance + reference.greeks.vega * 1e-12, where
        else:
            assert result.status is IVStatus.NOT_IDENTIFIABLE, where
    assert identifiable >= 450


def test_methods_agree_with_each_other() -> None:
    for model, option_type, vol, moneyness, t in ROUND_TRIP_CASES:
        inputs = _inputs(model, option_type, vol, moneyness, t)
        target = _price(model, inputs).price
        results = [implied_volatility(model, target, inputs, m) for m in SolverMethod]
        if all(r.converged for r in results):
            spread = max(r.volatility for r in results) - min(r.volatility for r in results)
            assert spread <= 2.0 * SETTINGS.max_volatility_uncertainty


def test_newton_needs_far_fewer_iterations_than_bisection() -> None:
    newton, bisection = [], []
    for model, option_type, vol, moneyness, t in ROUND_TRIP_CASES:
        inputs = _inputs(model, option_type, vol, moneyness, t)
        target = _price(model, inputs).price
        n = implied_volatility(model, target, inputs, SolverMethod.NEWTON)
        b = implied_volatility(model, target, inputs, SolverMethod.BISECTION)
        if n.converged and b.converged:
            newton.append(n.iterations)
            bisection.append(b.iterations)
    assert sum(newton) / len(newton) < 0.3 * sum(bisection) / len(bisection)


def test_newton_never_needs_bisection_from_the_inflection_point_guess() -> None:
    for model, option_type, vol, moneyness, t in ROUND_TRIP_CASES:
        inputs = _inputs(model, option_type, vol, moneyness, t)
        result = implied_volatility(model, _price(model, inputs).price, inputs)
        assert result.bisection_steps == 0


@pytest.mark.parametrize("guess", [9.9, 1e-9])
def test_newton_falls_back_to_bisection_from_a_poor_guess(guess: float) -> None:
    inputs = _inputs("black_scholes", OptionType.CALL, 0.15, 1.3, 0.5)
    target = _price("black_scholes", inputs).price
    result = implied_volatility("black_scholes", target, inputs, initial_guess=guess)
    assert result.converged
    assert result.bisection_steps > 0
    assert result.volatility == pytest.approx(0.15, abs=1e-10)


@pytest.mark.parametrize("model", list(UNDERLYINGS))
@pytest.mark.parametrize("option_type", list(OptionType))
@pytest.mark.parametrize("vol", [0.08, 0.25, 0.6])
@pytest.mark.parametrize("moneyness", [0.85, 1.0, 1.2])
def test_matches_quantlib_black_formula_implied_std_dev(
    model: str, option_type: OptionType, vol: float, moneyness: float
) -> None:
    t = 0.75
    inputs = _inputs(model, option_type, vol, moneyness, t)
    target = _price(model, inputs).price
    ours = implied_volatility(model, target, inputs).value()
    forward = inputs.underlying * math.exp((inputs.domestic_rate - carry_yield(model, inputs)) * t)
    discount = math.exp(-inputs.domestic_rate * t)
    ql_type = ql.Option.Call if option_type is OptionType.CALL else ql.Option.Put
    std_dev = ql.blackFormulaImpliedStdDev(ql_type, inputs.strike, forward, target, discount, 0.0, 0.2, 1e-14, 200)
    assert ours == pytest.approx(std_dev / math.sqrt(t), rel=1e-9)
    assert ours == pytest.approx(vol, rel=1e-9)


@pytest.mark.parametrize("model", list(UNDERLYINGS))
@pytest.mark.parametrize("option_type", list(OptionType))
def test_no_arbitrage_bounds_bracket_every_price(model: str, option_type: OptionType) -> None:
    for vol, moneyness, t in itertools.product(VOLS, MONEYNESS, EXPIRIES):
        inputs = _inputs(model, option_type, vol, moneyness, t)
        bounds = no_arbitrage_bounds(model, inputs)
        price = _price(model, inputs).price
        slack = 1e-12 * inputs.underlying
        assert bounds.lower - slack <= price <= bounds.upper + slack
    zero_vol = _inputs(model, option_type, 0.0, 0.9, 1.0)
    assert _price(model, zero_vol).price == pytest.approx(no_arbitrage_bounds(model, zero_vol).lower, abs=1e-14)


@pytest.mark.parametrize("model", list(UNDERLYINGS))
@pytest.mark.parametrize("method", list(SolverMethod), ids=lambda m: m.value)
def test_infeasible_and_degenerate_prices_return_explicit_statuses(model: str, method: SolverMethod) -> None:
    inputs = _inputs(model, OptionType.CALL, 0.3, 0.9, 1.0)
    bounds = no_arbitrage_bounds(model, inputs)
    s = inputs.underlying

    def status(price: float, case: OptionInputs = inputs) -> IVStatus:
        return implied_volatility(model, price, case, method).status

    assert status(bounds.lower - 1e-6 * s) is IVStatus.BELOW_LOWER_BOUND
    assert status(-1.0) is IVStatus.BELOW_LOWER_BOUND
    assert status(bounds.upper + 1e-6 * s) is IVStatus.ABOVE_UPPER_BOUND
    assert status(bounds.lower) is IVStatus.NOT_IDENTIFIABLE
    assert status(bounds.upper) is IVStatus.NOT_IDENTIFIABLE
    expired = inputs.with_changes(time_to_expiry=0.0)
    assert status(0.1 * s, expired) is IVStatus.NOT_IDENTIFIABLE
    assert status(0.2 * s, expired) is IVStatus.NOT_IDENTIFIABLE
    assert status(0.05 * s, expired) is IVStatus.BELOW_LOWER_BOUND
    beyond = _price(model, inputs.with_changes(volatility=12.0)).price
    assert status(beyond) is IVStatus.OUTSIDE_SEARCH_RANGE


def test_iteration_limit_is_reported_and_value_raises() -> None:
    inputs = _inputs("black_scholes", OptionType.PUT, 0.3, 1.1, 1.0)
    target = _price("black_scholes", inputs).price
    result = implied_volatility(
        "black_scholes", target, inputs, SolverMethod.BISECTION, SolverSettings(max_iterations=3)
    )
    assert result.status is IVStatus.MAX_ITERATIONS
    assert result.iterations == 3
    assert not result.converged
    with pytest.raises(ImpliedVolatilityError) as error:
        result.value()
    assert error.value.result is result
    assert "max_iterations" in str(error.value)


def test_not_identifiable_value_raises() -> None:
    inputs = _inputs("black_scholes", OptionType.CALL, 0.3, 1.0, 0.0)
    with pytest.raises(ImpliedVolatilityError):
        implied_volatility("black_scholes", 0.0, inputs).value()


@pytest.mark.parametrize(
    "model, price, inputs, settings, message",
    [
        ("black_scholes", math.nan, OptionInputs(OptionType.CALL, 100, 100, 0, 1, 0.01), None, "target_price"),
        ("black_scholes", 5.0, OptionInputs(OptionType.CALL, -1, 100, 0, 1, 0.01), None, "underlying"),
        ("black_scholes", 5.0, OptionInputs(OptionType.CALL, 100, 100, 0, 1, 0.01, 0.02), None, "foreign_rate"),
        ("black76", 5.0, OptionInputs(OptionType.CALL, 72.5, 75, 0, -1, 0.01), None, "time_to_expiry"),
        ("heston", 5.0, OptionInputs(OptionType.CALL, 100, 100, 0, 1, 0.01), None, "unknown model"),
        (
            "black_scholes",
            5.0,
            OptionInputs(OptionType.CALL, 100, 100, 0, 1, 0.01),
            SolverSettings(min_volatility=1.0, max_volatility=0.5),
            "max_volatility",
        ),
        (
            "black_scholes",
            5.0,
            OptionInputs(OptionType.CALL, 100, 100, 0, 1, 0.01),
            SolverSettings(max_iterations=0),
            "max_iterations",
        ),
    ],
)
def test_invalid_inputs_raise(model, price, inputs, settings, message) -> None:
    with pytest.raises(ValueError, match=message):
        implied_volatility(model, price, inputs, settings=settings)


def test_input_volatility_is_ignored() -> None:
    inputs = _inputs("garman_kohlhagen", OptionType.PUT, 0.11, 1.05, 0.5)
    target = _price("garman_kohlhagen", inputs).price
    a = implied_volatility("garman_kohlhagen", target, inputs)
    b = implied_volatility("garman_kohlhagen", target, inputs.with_changes(volatility=2.5))
    assert a.volatility == b.volatility
