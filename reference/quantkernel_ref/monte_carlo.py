from __future__ import annotations

import math
import time
from dataclasses import dataclass

from quantkernel_ref import black76, black_scholes, garman_kohlhagen
from quantkernel_ref.carry import carry_yield
from quantkernel_ref.normal import norm_ppf
from quantkernel_ref.rng import MASK64, Xoshiro256StarStar
from quantkernel_ref.types import OptionInputs
from quantkernel_ref.validation import validate_option_inputs

CONTEXT = "monte_carlo"
MODELS = {
    "black_scholes": (black_scholes.MODEL_NAME, False),
    "garman_kohlhagen": (garman_kohlhagen.MODEL_NAME, True),
    "black76": (black76.MODEL_NAME, False),
}


@dataclass(frozen=True, slots=True)
class MonteCarloSettings:
    paths: int = 100_000
    time_steps: int = 1
    seed: int = 42
    confidence_level: float = 0.95

    def validate(self) -> None:
        if self.paths < 2:
            raise ValueError(f"{CONTEXT}: paths must be at least 2")
        if self.time_steps < 1:
            raise ValueError(f"{CONTEXT}: time_steps must be at least 1")
        if not 0 <= self.seed <= MASK64:
            raise ValueError(f"{CONTEXT}: seed must be an unsigned 64-bit integer")
        if not (math.isfinite(self.confidence_level) and 0.0 < self.confidence_level < 1.0):
            raise ValueError(f"{CONTEXT}: confidence_level must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    price: float
    standard_error: float
    confidence_lower: float
    confidence_upper: float
    confidence_level: float
    observations: int
    time_steps: int
    seed: int
    discount_factor: float
    elapsed_seconds: float

    def contains(self, value: float) -> bool:
        return self.confidence_lower <= value <= self.confidence_upper


@dataclass(frozen=True, slots=True)
class Dynamics:
    spot: float
    drift: float
    volatility: float
    discount_factor: float


def risk_neutral_dynamics(model: str, inputs: OptionInputs) -> Dynamics:
    if model not in MODELS:
        raise ValueError(f"{CONTEXT}: unknown model {model!r}")
    name, allows_foreign = MODELS[model]
    validate_option_inputs(inputs, name, allows_foreign)
    return Dynamics(
        spot=inputs.underlying,
        drift=inputs.domestic_rate - carry_yield(model, inputs),
        volatility=inputs.volatility,
        discount_factor=math.exp(-inputs.domestic_rate * inputs.time_to_expiry),
    )


class RunningStatistics:
    __slots__ = ("count", "m2", "mean")

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, x: float) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    @property
    def sample_variance(self) -> float:
        return self.m2 / (self.count - 1) if self.count > 1 else math.nan


def price_european(model: str, inputs: OptionInputs, settings: MonteCarloSettings | None = None) -> MonteCarloResult:
    settings = settings or MonteCarloSettings()
    settings.validate()
    dynamics = risk_neutral_dynamics(model, inputs)
    started = time.perf_counter()

    t = inputs.time_to_expiry
    dt = t / settings.time_steps
    step_drift = (dynamics.drift - 0.5 * dynamics.volatility**2) * dt
    step_diffusion = dynamics.volatility * math.sqrt(dt)
    sign = inputs.option_type.sign
    strike = inputs.strike
    spot = dynamics.spot
    generator = Xoshiro256StarStar(settings.seed)
    stats = RunningStatistics()

    for _ in range(settings.paths):
        log_return = 0.0
        for _ in range(settings.time_steps):
            log_return += step_drift + step_diffusion * generator.normal()
        terminal = spot * math.exp(log_return)
        stats.add(max(sign * (terminal - strike), 0.0))

    discount = dynamics.discount_factor
    price = discount * stats.mean
    standard_error = discount * math.sqrt(stats.sample_variance / stats.count)
    z = norm_ppf(0.5 + 0.5 * settings.confidence_level)
    return MonteCarloResult(
        price=price,
        standard_error=standard_error,
        confidence_lower=price - z * standard_error,
        confidence_upper=price + z * standard_error,
        confidence_level=settings.confidence_level,
        observations=stats.count,
        time_steps=settings.time_steps,
        seed=settings.seed,
        discount_factor=discount,
        elapsed_seconds=time.perf_counter() - started,
    )


def simulate_paths(model: str, inputs: OptionInputs, paths: int, time_steps: int, seed: int) -> list[list[float]]:
    if paths < 1:
        raise ValueError(f"{CONTEXT}: paths must be at least 1")
    MonteCarloSettings(paths=2, time_steps=time_steps, seed=seed).validate()
    dynamics = risk_neutral_dynamics(model, inputs)
    dt = inputs.time_to_expiry / time_steps
    step_drift = (dynamics.drift - 0.5 * dynamics.volatility**2) * dt
    step_diffusion = dynamics.volatility * math.sqrt(dt)
    generator = Xoshiro256StarStar(seed)
    out = []
    for _ in range(paths):
        log_return = 0.0
        path = [dynamics.spot]
        for _ in range(time_steps):
            log_return += step_drift + step_diffusion * generator.normal()
            path.append(dynamics.spot * math.exp(log_return))
        out.append(path)
    return out
