from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from quantkernel_ref import fx_forward
from quantkernel_ref.normal import norm_cdf, norm_pdf, norm_ppf
from quantkernel_ref.types import OptionInputs, OptionType

from conftest import PRICERS

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "high_precision.json"
GENERATOR = REPO_ROOT / "scripts" / "generate_high_precision_fixtures.py"
GREEK_FIELDS = ("delta", "gamma", "vega", "theta", "rho_domestic", "rho_foreign")
RELATIVE = 1e-12
ABSOLUTE_PER_UNDERLYING = 1e-14

DATA = json.loads(FIXTURES.read_text())


def _within(ours: float, expected: float, absolute: float, relative: float = RELATIVE) -> bool:
    return abs(ours - expected) <= max(absolute, relative * abs(expected))


def _case_id(case: dict) -> str:
    return (
        f"{case['model']}-{case['option_type']}-K{case['strike']}-vol{case['volatility']}"
        f"-T{case['time_to_expiry']:.4g}-rd{case['domestic_rate']}"
    )


@pytest.mark.parametrize("case", DATA["options"], ids=_case_id)
def test_prices_and_greeks_match_50_digit_reference(case: dict) -> None:
    inputs = OptionInputs(
        option_type=OptionType(case["option_type"]),
        underlying=case["underlying"],
        strike=case["strike"],
        volatility=case["volatility"],
        time_to_expiry=case["time_to_expiry"],
        domestic_rate=case["domestic_rate"],
        foreign_rate=case["foreign_rate"],
    )
    result = PRICERS[case["model"]](inputs)
    absolute = ABSOLUTE_PER_UNDERLYING * inputs.underlying
    assert _within(result.price, float(case["price"]), absolute), (result.price, case["price"])
    for field in GREEK_FIELDS:
        ours = getattr(result.greeks, field)
        assert _within(ours, float(case[field]), absolute), (field, ours, case[field])


@pytest.mark.parametrize("case", DATA["fx_forwards"], ids=lambda c: f"S{c['spot']}-T{c['time_to_maturity']}")
def test_fx_forwards_match_50_digit_reference(case: dict) -> None:
    fwd = fx_forward.forward_rate(case["spot"], case["domestic_rate"], case["foreign_rate"], case["time_to_maturity"])
    pv = fx_forward.long_forward_present_value(
        case["spot"],
        case["domestic_rate"],
        case["foreign_rate"],
        case["time_to_maturity"],
        case["contracted_rate"],
        case["foreign_notional"],
    )
    assert _within(fwd, float(case["forward_rate"]), 0.0, 1e-14)
    notional_scale = case["foreign_notional"] * case["spot"]
    assert _within(pv, float(case["long_present_value"]), 1e-13 * notional_scale)


@pytest.mark.parametrize("case", DATA["normal"], ids=lambda c: f"x{c['x']}")
def test_normal_distribution_matches_50_digit_reference(case: dict) -> None:
    expected_cdf = float(case["cdf"])
    expected_pdf = float(case["pdf"])
    if expected_cdf > 1e-300:
        assert _within(norm_cdf(case["x"]), expected_cdf, 0.0, 1e-13)
    else:
        assert abs(norm_cdf(case["x"]) - expected_cdf) < 1e-320
    if expected_pdf > 1e-300:
        assert _within(norm_pdf(case["x"]), expected_pdf, 0.0, 1e-13)


def test_fixture_file_is_not_stale() -> None:
    spec = importlib.util.spec_from_file_location("generate_high_precision_fixtures", GENERATOR)
    assert spec is not None and spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    assert generator.option_cases() == DATA["options"]
    assert generator.forward_cases() == DATA["fx_forwards"]
    assert generator.normal_cases() == DATA["normal"]
    assert generator.inverse_normal_cases() == DATA["inverse_normal"]


def test_cpp_fixture_csvs_match_json() -> None:
    spec = importlib.util.spec_from_file_location("generate_high_precision_fixtures", GENERATOR)
    assert spec is not None and spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    for name, text in generator.cpp_documents(DATA).items():
        assert (generator.CPP_DATA_DIR / name).read_text() == text, name


@pytest.mark.parametrize("case", DATA["inverse_normal"], ids=lambda c: f"p{c['p']}")
def test_inverse_normal_matches_50_digit_reference(case: dict) -> None:
    expected = float(case["ppf"])
    assert norm_ppf(case["p"]) == pytest.approx(expected, rel=2e-15, abs=1e-300)
