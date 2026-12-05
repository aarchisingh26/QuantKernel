from __future__ import annotations

import math
import os
import random
import subprocess
from pathlib import Path

import pytest

from quantkernel_ref.implied_volatility import IVStatus, SolverMethod, SolverSettings, implied_volatility
from quantkernel_ref.monte_carlo import MonteCarloSettings, price_european
from quantkernel_ref.types import OptionInputs, OptionType

from conftest import PRICERS, UNDERLYINGS

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_CANDIDATES = (
    REPO_ROOT / "cpp-engine" / "build" / "release" / "qk_price",
    REPO_ROOT / "cpp-engine" / "build" / "debug" / "qk_price",
)
FIELDS = ("price", "intrinsic_value", "time_value", "delta", "gamma", "vega", "theta", "rho_domestic", "rho_foreign")
RELATIVE = 1e-12
ABSOLUTE_PER_UNDERLYING = 1e-14


def _cli() -> Path:
    for candidate in CLI_CANDIDATES:
        if candidate.exists():
            return candidate
    if os.environ.get("QK_REQUIRE_CPP") == "1":
        pytest.fail("qk_price is not built; run `make cpp-build` first")
    pytest.skip("qk_price is not built; run `make cpp-build` to enable the C++ cross-check")


def _run(rows: list[tuple[str, OptionInputs]]) -> list[list[str]]:
    lines = [
        ",".join(
            [
                model,
                inputs.option_type.value,
                *(
                    repr(v)
                    for v in (
                        inputs.underlying,
                        inputs.strike,
                        inputs.volatility,
                        inputs.time_to_expiry,
                        inputs.domestic_rate,
                        inputs.foreign_rate,
                    )
                ),
            ]
        )
        for model, inputs in rows
    ]
    completed = subprocess.run(
        [str(_cli())], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True, timeout=120
    )
    out = [line.split(",") for line in completed.stdout.splitlines()]
    assert len(out) == len(rows)
    return out


def _value(result, field: str) -> float:
    return getattr(result, field) if hasattr(result, field) else getattr(result.greeks, field)


def _random_contracts(seed: int, count: int) -> list[tuple[str, OptionInputs]]:
    rng = random.Random(seed)
    rows = []
    for model, s in UNDERLYINGS.items():
        for _ in range(count):
            rows.append(
                (
                    model,
                    OptionInputs(
                        option_type=rng.choice(list(OptionType)),
                        underlying=s,
                        strike=s * math.exp(rng.uniform(-1.0, 1.0)),
                        volatility=rng.choice([0.0, rng.uniform(1e-4, 2.0)]),
                        time_to_expiry=rng.choice([0.0, rng.uniform(1e-4, 30.0)]),
                        domestic_rate=rng.uniform(-0.03, 0.15),
                        foreign_rate=rng.uniform(-0.03, 0.15) if model == "garman_kohlhagen" else 0.0,
                    ),
                )
            )
    return rows


@pytest.mark.parametrize("seed", [3, 17, 101])
def test_cpp_engine_agrees_with_python_reference(seed: int) -> None:
    rows = _random_contracts(seed, 1000)
    for (model, inputs), out in zip(rows, _run(rows), strict=True):
        assert out[0] == "ok", (model, inputs, out)
        ours = PRICERS[model](inputs)
        native = dict(zip(FIELDS, map(float, out[1:]), strict=True))
        absolute = ABSOLUTE_PER_UNDERLYING * inputs.underlying
        for field in FIELDS:
            expected = _value(ours, field)
            actual = native[field]
            if math.isinf(expected) or math.isinf(actual):
                assert expected == actual, (field, model, inputs)
                continue
            assert abs(actual - expected) <= max(absolute, RELATIVE * abs(expected)), (
                field,
                model,
                inputs,
                expected,
                actual,
            )


@pytest.mark.parametrize(
    "model, inputs",
    [
        ("black_scholes", OptionInputs(OptionType.CALL, -1.0, 100.0, 0.2, 1.0, 0.01)),
        ("black_scholes", OptionInputs(OptionType.CALL, 100.0, 100.0, 0.2, 1.0, 0.01, 0.02)),
        ("garman_kohlhagen", OptionInputs(OptionType.PUT, 1.39, 0.0, 0.1, 1.0, 0.03, 0.04)),
        ("garman_kohlhagen", OptionInputs(OptionType.PUT, 1.39, 1.4, -0.1, 1.0, 0.03, 0.04)),
        ("black76", OptionInputs(OptionType.CALL, -37.63, 20.0, 0.5, 0.1, 0.0)),
        ("black76", OptionInputs(OptionType.CALL, 72.5, 75.0, 0.3, -1.0, 0.0)),
        ("black76", OptionInputs(OptionType.CALL, 72.5, 75.0, math.nan, 1.0, 0.0)),
    ],
)
def test_both_implementations_reject_the_same_invalid_inputs(model: str, inputs: OptionInputs) -> None:
    with pytest.raises(ValueError) as python_error:
        PRICERS[model](inputs)
    out = _run([(model, inputs)])[0]
    assert out[0] == "error"
    assert out[1] in str(python_error.value)


@pytest.mark.parametrize("method", [SolverMethod.NEWTON, SolverMethod.BISECTION], ids=lambda m: m.value)
def test_cpp_implied_volatility_agrees_with_python_reference(method: SolverMethod) -> None:
    rng = random.Random(29)
    cases = []
    for model, inputs in _random_contracts(7, 400):
        true_vol = rng.uniform(0.01, 2.5)
        priced = inputs.with_changes(volatility=true_vol, time_to_expiry=max(inputs.time_to_expiry, 1e-3))
        target = PRICERS[model](priced).price * rng.choice([1.0, 1.0, 1.0, 0.5, 1.5])
        cases.append((model, priced, target))
    lines = [
        ",".join(
            [
                "iv",
                model,
                inputs.option_type.value,
                repr(target),
                *(
                    repr(v)
                    for v in (
                        inputs.underlying,
                        inputs.strike,
                        inputs.time_to_expiry,
                        inputs.domestic_rate,
                        inputs.foreign_rate,
                    )
                ),
                method.value,
            ]
        )
        for model, inputs, target in cases
    ]
    completed = subprocess.run(
        [str(_cli())], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True, timeout=120
    )
    rows = [line.split(",") for line in completed.stdout.splitlines()]
    assert len(rows) == len(cases)
    statuses = set()
    for (model, inputs, target), row in zip(cases, rows, strict=True):
        assert row[0] == "ok", row
        ours = implied_volatility(model, target, inputs, method)
        statuses.add(ours.status)
        assert row[1] == ours.status.value, (model, inputs, target)
        if ours.converged:
            guaranteed = max(1e-10, 2.0 * SolverSettings().price_tolerance / ours.vega)
            assert abs(float(row[2]) - ours.volatility) <= guaranteed, (model, inputs, target)
            assert abs(int(row[3]) - ours.iterations) <= 1
            assert int(row[4]) == ours.bisection_steps
    assert {IVStatus.CONVERGED, IVStatus.NOT_IDENTIFIABLE} <= statuses
    assert statuses & {IVStatus.BELOW_LOWER_BOUND, IVStatus.ABOVE_UPPER_BOUND}


@pytest.mark.parametrize("model", list(UNDERLYINGS))
@pytest.mark.parametrize("steps", [1, 4])
def test_cpp_monte_carlo_matches_python_for_the_same_seed(model: str, steps: int) -> None:
    s = UNDERLYINGS[model]
    rf = 0.04 if model == "garman_kohlhagen" else 0.0
    cases = [
        OptionInputs(OptionType.CALL, s, s * 1.05, 0.25, 0.75, 0.03, rf),
        OptionInputs(OptionType.PUT, s, s * 0.9, 0.6, 2.0, -0.01, rf),
    ]
    lines = []
    for seed, inputs in enumerate(cases, start=11):
        values = (inputs.underlying, inputs.strike, inputs.volatility, inputs.time_to_expiry)
        rates = (inputs.domestic_rate, inputs.foreign_rate)
        lines.append(
            ",".join(["mc", model, inputs.option_type.value, *map(repr, values), *map(repr, rates)])
            + f",20000,{steps},{seed}"
        )
    completed = subprocess.run(
        [str(_cli())], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True, timeout=120
    )
    rows = [line.split(",") for line in completed.stdout.splitlines()]
    for seed, (inputs, row) in enumerate(zip(cases, rows, strict=True), start=11):
        assert row[0] == "ok", row
        ours = price_european(model, inputs, MonteCarloSettings(paths=20_000, time_steps=steps, seed=seed))
        assert float(row[1]) == pytest.approx(ours.price, rel=1e-12)
        assert float(row[2]) == pytest.approx(ours.standard_error, rel=1e-10)
        assert float(row[3]) == pytest.approx(ours.confidence_lower, rel=1e-10)
        assert float(row[4]) == pytest.approx(ours.confidence_upper, rel=1e-10)
        assert int(row[5]) == ours.observations
