from __future__ import annotations

import math
import statistics

import pytest

from quantkernel_ref.carry import carry_yield
from quantkernel_ref.monte_carlo import (
    MonteCarloSettings,
    RunningStatistics,
    price_european,
    risk_neutral_dynamics,
    simulate_paths,
)
from quantkernel_ref.normal import norm_cdf, norm_pdf, norm_ppf
from quantkernel_ref.rng import SplitMix64, Xoshiro256StarStar
from quantkernel_ref.types import OptionInputs, OptionType

from conftest import PRICERS

CONTRACTS = {
    "black_scholes": OptionInputs(OptionType.CALL, 100.0, 105.0, 0.2, 0.75, 0.04),
    "garman_kohlhagen": OptionInputs(OptionType.CALL, 1.39, 1.40, 0.12, 0.5, 0.03, 0.04),
    "black76": OptionInputs(OptionType.CALL, 72.5, 75.0, 0.35, 0.5, 0.045),
}


def test_splitmix64_matches_published_outputs() -> None:
    mixer = SplitMix64(1234567)
    assert [mixer.next() for _ in range(5)] == [
        6457827717110365317,
        3203168211198807973,
        9817491932198370423,
        4593380528125082431,
        16408922859458223821,
    ]


def test_xoshiro256starstar_matches_reference_outputs() -> None:
    generator = Xoshiro256StarStar.from_state([1, 2, 3, 4])
    assert [generator.next() for _ in range(6)] == [
        11520,
        0,
        1509978240,
        1215971899390074240,
        1216172134540287360,
        607988272756665600,
    ]


def test_generator_rejects_invalid_seed_and_state() -> None:
    with pytest.raises(ValueError):
        Xoshiro256StarStar(-1)
    with pytest.raises(ValueError):
        Xoshiro256StarStar(2**64)
    with pytest.raises(ValueError):
        Xoshiro256StarStar.from_state([0, 0, 0, 0])


def test_uniform_and_normal_sample_moments() -> None:
    generator = Xoshiro256StarStar(11)
    n = 100_000
    uniforms = [generator.uniform() for _ in range(n)]
    assert min(uniforms) > 0.0 and max(uniforms) < 1.0
    assert statistics.fmean(uniforms) == pytest.approx(0.5, abs=4.0 * math.sqrt(1 / 12 / n))
    assert statistics.variance(uniforms) == pytest.approx(1 / 12, abs=4.0 * math.sqrt(1 / 180 / n))
    normals = [generator.normal() for _ in range(n)]
    assert statistics.fmean(normals) == pytest.approx(0.0, abs=4.0 / math.sqrt(n))
    assert statistics.variance(normals) == pytest.approx(1.0, abs=4.0 * math.sqrt(2.0 / n))
    assert statistics.fmean(z**3 for z in normals) == pytest.approx(0.0, abs=4.0 * math.sqrt(15.0 / n))
    assert statistics.fmean(z**4 for z in normals) == pytest.approx(3.0, abs=4.0 * math.sqrt(96.0 / n))


def test_inverse_normal_inverts_cdf_and_handles_endpoints() -> None:
    for i in range(-64, 65):
        x = i / 8.0
        p = norm_cdf(x)
        tolerance = 1e-13 * max(1.0, abs(x)) + 2.0 * math.ulp(1.0) * p / norm_pdf(x)
        assert norm_ppf(p) == pytest.approx(x, abs=tolerance)
    for p in (2.0**-40, 0.0625, 0.25, 0.375):
        assert norm_ppf(p) == -norm_ppf(1.0 - p)
    assert norm_ppf(0.0) == -math.inf
    assert norm_ppf(1.0) == math.inf
    for bad in (-0.1, 1.5, math.nan):
        with pytest.raises(ValueError):
            norm_ppf(bad)


def test_running_statistics_match_two_pass_formulas() -> None:
    generator = Xoshiro256StarStar(5)
    data = [1e6 + generator.normal() for _ in range(10_000)]
    stats = RunningStatistics()
    for x in data:
        stats.add(x)
    assert stats.count == len(data)
    assert stats.mean == pytest.approx(statistics.fmean(data), rel=1e-13)
    assert stats.sample_variance == pytest.approx(statistics.variance(data), rel=1e-9)


@pytest.mark.parametrize("model", list(CONTRACTS))
def test_fixed_seed_reproduces_exactly(model: str) -> None:
    inputs = CONTRACTS[model]
    a = price_european(model, inputs, MonteCarloSettings(paths=5_000, seed=99))
    b = price_european(model, inputs, MonteCarloSettings(paths=5_000, seed=99))
    c = price_european(model, inputs, MonteCarloSettings(paths=5_000, seed=100))
    assert (a.price, a.standard_error, a.confidence_lower, a.confidence_upper) == (
        b.price,
        b.standard_error,
        b.confidence_lower,
        b.confidence_upper,
    )
    assert a.price != c.price
    assert a.observations == 5_000
    assert a.elapsed_seconds >= 0.0


@pytest.mark.parametrize("model", list(CONTRACTS))
def test_dynamics_use_the_correct_risk_neutral_drift(model: str) -> None:
    inputs = CONTRACTS[model]
    dynamics = risk_neutral_dynamics(model, inputs)
    expected = {"black_scholes": 0.04, "garman_kohlhagen": 0.03 - 0.04, "black76": 0.0}[model]
    assert dynamics.drift == pytest.approx(expected, abs=1e-16)
    assert dynamics.discount_factor == math.exp(-inputs.domestic_rate * inputs.time_to_expiry)


@pytest.mark.parametrize("model", list(CONTRACTS))
@pytest.mark.parametrize("option_type", list(OptionType))
@pytest.mark.parametrize("moneyness", [0.8, 1.2])
def test_zero_volatility_gives_exact_discounted_payoff(model: str, option_type: OptionType, moneyness: float) -> None:
    base = CONTRACTS[model]
    inputs = base.with_changes(option_type=option_type, volatility=0.0, strike=base.underlying * moneyness)
    result = price_european(model, inputs, MonteCarloSettings(paths=100, seed=3))
    assert result.price == pytest.approx(PRICERS[model](inputs).price, abs=1e-14 * inputs.underlying)
    assert result.standard_error == 0.0


@pytest.mark.parametrize("model", list(CONTRACTS))
def test_at_expiry_price_is_intrinsic(model: str) -> None:
    inputs = CONTRACTS[model].with_changes(option_type=OptionType.PUT, time_to_expiry=0.0)
    result = price_european(model, inputs, MonteCarloSettings(paths=100, seed=3))
    assert result.price == max(inputs.strike - inputs.underlying, 0.0)
    assert result.standard_error == 0.0


@pytest.mark.parametrize("model", list(CONTRACTS))
def test_discounted_underlying_is_a_martingale(model: str) -> None:
    inputs = CONTRACTS[model].with_changes(strike=1e-9 * CONTRACTS[model].underlying)
    result = price_european(model, inputs, MonteCarloSettings(paths=50_000, seed=17))
    t = inputs.time_to_expiry
    expected = inputs.underlying * math.exp(-carry_yield(model, inputs) * t) - inputs.strike * result.discount_factor
    assert abs(result.price - expected) <= 4.0 * result.standard_error


@pytest.mark.parametrize("model", list(CONTRACTS))
def test_terminal_and_stepped_sampling_agree_with_analytical(model: str) -> None:
    inputs = CONTRACTS[model]
    exact = PRICERS[model](inputs).price
    for steps in (1, 8):
        result = price_european(model, inputs, MonteCarloSettings(paths=30_000, time_steps=steps, seed=21))
        assert abs(result.price - exact) <= 4.0 * result.standard_error
        assert result.time_steps == steps


def test_confidence_interval_width_matches_level() -> None:
    inputs = CONTRACTS["black_scholes"]
    for level in (0.5, 0.9, 0.95, 0.99):
        r = price_european("black_scholes", inputs, MonteCarloSettings(paths=2_000, seed=5, confidence_level=level))
        z = norm_ppf(0.5 + 0.5 * level)
        assert r.confidence_upper - r.price == pytest.approx(z * r.standard_error, rel=1e-12)
        assert r.price - r.confidence_lower == pytest.approx(z * r.standard_error, rel=1e-12)


def test_repeated_seed_coverage_and_standard_error_scaling() -> None:
    inputs = CONTRACTS["garman_kohlhagen"]
    exact = PRICERS["garman_kohlhagen"](inputs).price
    seeds = 300
    results = [
        price_european("garman_kohlhagen", inputs, MonteCarloSettings(paths=2_000, seed=s)) for s in range(1, seeds + 1)
    ]
    coverage = sum(r.contains(exact) for r in results) / seeds
    assert abs(coverage - 0.95) <= 3.0 * math.sqrt(0.95 * 0.05 / seeds)
    z_scores = [(r.price - exact) / r.standard_error for r in results]
    assert abs(statistics.fmean(z_scores)) <= 3.0 / math.sqrt(seeds)
    assert statistics.stdev(z_scores) == pytest.approx(1.0, abs=0.15)
    small = statistics.fmean(r.standard_error for r in results[:50])
    large = statistics.fmean(
        price_european("garman_kohlhagen", inputs, MonteCarloSettings(paths=8_000, seed=s)).standard_error
        for s in range(1, 51)
    )
    assert large / small == pytest.approx(0.5, abs=0.03)


def test_simulated_paths_share_the_pricing_stream() -> None:
    inputs = CONTRACTS["black_scholes"]
    paths = simulate_paths("black_scholes", inputs, paths=300, time_steps=6, seed=77)
    assert len(paths) == 300 and all(len(p) == 7 and p[0] == inputs.underlying for p in paths)
    result = price_european("black_scholes", inputs, MonteCarloSettings(paths=300, time_steps=6, seed=77))
    payoff = statistics.fmean(max(p[-1] - inputs.strike, 0.0) for p in paths)
    assert result.price == pytest.approx(result.discount_factor * payoff, rel=1e-12)


@pytest.mark.parametrize(
    "settings, message",
    [
        (MonteCarloSettings(paths=1), "paths"),
        (MonteCarloSettings(time_steps=0), "time_steps"),
        (MonteCarloSettings(seed=-1), "seed"),
        (MonteCarloSettings(confidence_level=1.0), "confidence_level"),
        (MonteCarloSettings(confidence_level=math.nan), "confidence_level"),
    ],
)
def test_invalid_settings_raise(settings: MonteCarloSettings, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        price_european("black_scholes", CONTRACTS["black_scholes"], settings)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="volatility"):
        price_european("black_scholes", CONTRACTS["black_scholes"].with_changes(volatility=-0.1))
    with pytest.raises(ValueError, match="foreign_rate"):
        price_european("black76", CONTRACTS["black76"].with_changes(foreign_rate=0.01))
    with pytest.raises(ValueError, match="unknown model"):
        price_european("heston", CONTRACTS["black_scholes"])
    with pytest.raises(ValueError, match="paths"):
        simulate_paths("black76", CONTRACTS["black76"], paths=0, time_steps=4, seed=1)
