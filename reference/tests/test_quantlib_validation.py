from __future__ import annotations

import csv
import importlib.util
import random
from pathlib import Path

import pytest

from quantkernel_ref.types import OptionInputs, OptionType

from conftest import PRICERS, UNDERLYINGS
from quantlib_oracle import quantlib_price, year_fraction

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_CSV = REPO_ROOT / "cpp-engine" / "tests" / "data" / "quantlib_reference.csv"
GENERATOR = REPO_ROOT / "scripts" / "generate_quantlib_reference.py"
GREEK_FIELDS = ("delta", "gamma", "vega", "theta", "rho_domestic", "rho_foreign")
RELATIVE_TOLERANCE = 1e-10
STALENESS_RELATIVE = 1e-12
STALENESS_ABSOLUTE_PER_UNDERLYING = 1e-13
INPUT_FIELDS = ("underlying", "strike", "volatility", "time_to_expiry", "domestic_rate", "foreign_rate")
OUTPUT_FIELDS = ("price", *GREEK_FIELDS)


def _close(ours: float, reference: float, absolute: float) -> bool:
    return abs(ours - reference) <= max(absolute, RELATIVE_TOLERANCE * abs(reference))


def _random_cases(model: str, count: int, seed: int) -> list[tuple[OptionInputs, int]]:
    rng = random.Random(seed)
    s = UNDERLYINGS[model]
    cases = []
    for _ in range(count):
        days = rng.randint(1, 3650)
        rf = rng.uniform(-0.01, 0.08) if model == "garman_kohlhagen" else 0.0
        inputs = OptionInputs(
            option_type=rng.choice(list(OptionType)),
            underlying=s,
            strike=round(s * rng.uniform(0.5, 1.8), 6),
            volatility=rng.uniform(0.01, 1.2),
            time_to_expiry=year_fraction(days),
            domestic_rate=rng.uniform(-0.01, 0.08),
            foreign_rate=rf,
        )
        cases.append((inputs, days))
    return cases


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_reference_matches_live_quantlib_on_random_contracts(model: str, seed: int) -> None:
    for inputs, days in _random_cases(model, 200, seed):
        ours = PRICERS[model](inputs)
        oracle = quantlib_price(model, inputs, days)
        absolute = 1e-12 * inputs.underlying
        assert _close(ours.price, oracle.price, absolute), (inputs, ours.price, oracle.price)
        for field in GREEK_FIELDS:
            mine, theirs = getattr(ours.greeks, field), getattr(oracle, field)
            assert _close(mine, theirs, absolute), (field, inputs, mine, theirs)


def test_reference_matches_golden_file_used_by_cpp_tests() -> None:
    with GOLDEN_CSV.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1080
    for row in rows:
        inputs = OptionInputs(
            option_type=OptionType(row["option_type"]),
            underlying=float(row["underlying"]),
            strike=float(row["strike"]),
            volatility=float(row["volatility"]),
            time_to_expiry=float(row["time_to_expiry"]),
            domestic_rate=float(row["domestic_rate"]),
            foreign_rate=float(row["foreign_rate"]),
        )
        ours = PRICERS[row["model"]](inputs)
        absolute = 1e-12 * inputs.underlying
        assert _close(ours.price, float(row["price"]), absolute), row
        for field in GREEK_FIELDS:
            assert _close(getattr(ours.greeks, field), float(row[field]), absolute), (field, row)


def test_golden_file_is_not_stale() -> None:
    spec = importlib.util.spec_from_file_location("generate_quantlib_reference", GENERATOR)
    assert spec is not None and spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    regenerated = generator.generate_rows()
    with GOLDEN_CSV.open() as handle:
        stored = list(csv.DictReader(handle))
    assert len(regenerated) == len(stored)
    for fresh, saved in zip(regenerated, stored, strict=True):
        assert fresh["model"] == saved["model"]
        assert fresh["option_type"] == saved["option_type"]
        for key in INPUT_FIELDS:
            assert float(saved[key]) == float(fresh[key]), key
        absolute = STALENESS_ABSOLUTE_PER_UNDERLYING * float(fresh["underlying"])
        for key in OUTPUT_FIELDS:
            assert float(saved[key]) == pytest.approx(float(fresh[key]), rel=STALENESS_RELATIVE, abs=absolute), key
