from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from scipy.optimize import brentq

from quantkernel_ref import black76, black_scholes, garman_kohlhagen
from quantkernel_ref.types import OptionInputs, OptionType, PricingResult
from quantkernel_ref.validation import require_finite, validate_option_inputs

MODELS: dict[str, tuple[Callable[[OptionInputs], PricingResult], bool]] = {
    "black_scholes": (black_scholes.price, False),
    "garman_kohlhagen": (garman_kohlhagen.price, True),
    "black76": (black76.price, False),
}
MODEL_NAMES = {
    "black_scholes": black_scholes.MODEL_NAME,
    "garman_kohlhagen": garman_kohlhagen.MODEL_NAME,
    "black76": black76.MODEL_NAME,
}
CONTEXT = "implied_volatility"


class SolverMethod(Enum):
    BISECTION = "bisection"
    NEWTON = "newton"
    BRENT = "brent"


class IVStatus(Enum):
    CONVERGED = "converged"
    BELOW_LOWER_BOUND = "below_lower_bound"
    ABOVE_UPPER_BOUND = "above_upper_bound"
    NOT_IDENTIFIABLE = "not_identifiable"
    OUTSIDE_SEARCH_RANGE = "outside_search_range"
    MAX_ITERATIONS = "max_iterations"


@dataclass(frozen=True, slots=True)
class SolverSettings:
    volatility_tolerance: float = 1e-12
    price_tolerance: float = 1e-12
    max_iterations: int = 200
    min_volatility: float = 1e-9
    max_volatility: float = 10.0
    max_volatility_uncertainty: float = 1e-8

    def validate(self) -> None:
        for name in ("volatility_tolerance", "price_tolerance", "min_volatility", "max_volatility_uncertainty"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{CONTEXT}: {name} must be strictly positive")
        if not (math.isfinite(self.max_volatility) and self.max_volatility > self.min_volatility):
            raise ValueError(f"{CONTEXT}: max_volatility must be greater than min_volatility")
        if self.max_iterations < 1:
            raise ValueError(f"{CONTEXT}: max_iterations must be at least 1")


@dataclass(frozen=True, slots=True)
class PriceBounds:
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class ImpliedVolatilityResult:
    status: IVStatus
    method: SolverMethod
    volatility: float
    iterations: int
    bisection_steps: int
    price_error: float
    vega: float
    bounds: PriceBounds

    @property
    def converged(self) -> bool:
        return self.status is IVStatus.CONVERGED

    def value(self) -> float:
        if not self.converged:
            raise ImpliedVolatilityError(self)
        return self.volatility


class ImpliedVolatilityError(ValueError):
    def __init__(self, result: ImpliedVolatilityResult) -> None:
        super().__init__(f"{CONTEXT}: {result.status.value} ({result.method.value})")
        self.result = result


def carry_yield(model: str, inputs: OptionInputs) -> float:
    if model == "black_scholes":
        return 0.0
    if model == "garman_kohlhagen":
        return inputs.foreign_rate
    if model == "black76":
        return inputs.domestic_rate
    raise ValueError(f"{CONTEXT}: unknown model {model!r}")


def no_arbitrage_bounds(model: str, inputs: OptionInputs) -> PriceBounds:
    t = inputs.time_to_expiry
    underlying_pv = inputs.underlying * math.exp(-carry_yield(model, inputs) * t)
    strike_pv = inputs.strike * math.exp(-inputs.domestic_rate * t)
    if inputs.option_type is OptionType.CALL:
        return PriceBounds(max(underlying_pv - strike_pv, 0.0), underlying_pv)
    return PriceBounds(max(strike_pv - underlying_pv, 0.0), strike_pv)


def _initial_guess(model: str, inputs: OptionInputs, low: float, high: float) -> float:
    t = inputs.time_to_expiry
    forward = inputs.underlying * math.exp((inputs.domestic_rate - carry_yield(model, inputs)) * t)
    guess = math.sqrt(2.0 * abs(math.log(forward / inputs.strike)) / t)
    if guess == 0.0:
        guess = 0.2
    return min(max(guess, low), high)


def implied_volatility(
    model: str,
    target_price: float,
    inputs: OptionInputs,
    method: SolverMethod = SolverMethod.NEWTON,
    settings: SolverSettings | None = None,
    initial_guess: float | None = None,
) -> ImpliedVolatilityResult:
    if model not in MODELS:
        raise ValueError(f"{CONTEXT}: unknown model {model!r}")
    settings = settings or SolverSettings()
    settings.validate()
    pricer, allows_foreign = MODELS[model]
    base = inputs.with_changes(volatility=0.0)
    validate_option_inputs(base, MODEL_NAMES[model], allows_foreign)
    require_finite(target_price, CONTEXT, "target_price")
    if initial_guess is not None:
        require_finite(initial_guess, CONTEXT, "initial_guess")

    bounds = no_arbitrage_bounds(model, base)
    tolerance = max(settings.price_tolerance, 16.0 * math.ulp(1.0) * base.underlying)

    def outcome(status: IVStatus, sigma: float = math.nan, iterations: int = 0, fallbacks: int = 0):
        error, vega = math.nan, math.nan
        if math.isfinite(sigma):
            result = pricer(base.with_changes(volatility=sigma))
            error, vega = result.price - target_price, result.greeks.vega
        return ImpliedVolatilityResult(status, method, sigma, iterations, fallbacks, error, vega, bounds)

    if target_price < bounds.lower - tolerance:
        return outcome(IVStatus.BELOW_LOWER_BOUND)
    if target_price > bounds.upper + tolerance:
        return outcome(IVStatus.ABOVE_UPPER_BOUND)
    if (
        base.time_to_expiry == 0.0
        or target_price <= bounds.lower + tolerance
        or target_price >= bounds.upper - tolerance
    ):
        return outcome(IVStatus.NOT_IDENTIFIABLE)

    def residual(sigma: float) -> float:
        return pricer(base.with_changes(volatility=sigma)).price - target_price

    low, high = settings.min_volatility, settings.max_volatility
    if residual(low) > tolerance or residual(high) < -tolerance:
        return outcome(IVStatus.OUTSIDE_SEARCH_RANGE)

    def finish(sigma: float, iterations: int, fallbacks: int) -> ImpliedVolatilityResult:
        vega = pricer(base.with_changes(volatility=sigma)).greeks.vega
        identifiable = vega > 0.0 and tolerance / vega <= settings.max_volatility_uncertainty
        status = IVStatus.CONVERGED if identifiable else IVStatus.NOT_IDENTIFIABLE
        return outcome(status, sigma, iterations, fallbacks)

    if method is SolverMethod.BRENT:
        root, info = brentq(
            residual,
            low,
            high,
            xtol=settings.volatility_tolerance,
            maxiter=settings.max_iterations,
            full_output=True,
            disp=False,
        )
        if not info.converged:
            return outcome(IVStatus.MAX_ITERATIONS, root, info.iterations)
        return finish(root, info.iterations, 0)

    if method is SolverMethod.NEWTON:
        sigma = _initial_guess(model, base, low, high) if initial_guess is None else min(max(initial_guess, low), high)
    else:
        sigma = 0.5 * (low + high)
    fallbacks = 0
    for iteration in range(1, settings.max_iterations + 1):
        result = pricer(base.with_changes(volatility=sigma))
        error = result.price - target_price
        if abs(error) <= tolerance:
            return finish(sigma, iteration, fallbacks)
        if error > 0.0:
            high = sigma
        else:
            low = sigma
        if high - low <= settings.volatility_tolerance:
            return finish(0.5 * (low + high), iteration, fallbacks)
        candidate = math.nan
        if method is SolverMethod.NEWTON and result.greeks.vega > 0.0:
            candidate = sigma - error / result.greeks.vega
        if not (low < candidate < high):
            candidate = 0.5 * (low + high)
            if method is SolverMethod.NEWTON:
                fallbacks += 1
        if abs(candidate - sigma) <= settings.volatility_tolerance:
            return finish(candidate, iteration, fallbacks)
        sigma = candidate
    return outcome(IVStatus.MAX_ITERATIONS, sigma, settings.max_iterations, fallbacks)
