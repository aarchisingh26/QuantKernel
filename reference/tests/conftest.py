from __future__ import annotations

import itertools
from collections.abc import Callable

import pytest

from quantkernel_ref import black76, black_scholes, garman_kohlhagen
from quantkernel_ref.types import OptionInputs, OptionType, PricingResult

PRICERS: dict[str, Callable[[OptionInputs], PricingResult]] = {
    "black_scholes": black_scholes.price,
    "garman_kohlhagen": garman_kohlhagen.price,
    "black76": black76.price,
}

PARITY: dict[str, Callable[[float, float, OptionInputs], float]] = {
    "black_scholes": black_scholes.put_call_parity_residual,
    "garman_kohlhagen": garman_kohlhagen.put_call_parity_residual,
    "black76": black76.put_call_parity_residual,
}

UNDERLYINGS = {"black_scholes": 100.0, "garman_kohlhagen": 1.39, "black76": 72.5}


def scenario_grid(model: str) -> list[OptionInputs]:
    s = UNDERLYINGS[model]
    foreign_rates = (-0.005, 0.02) if model == "garman_kohlhagen" else (0.0,)
    return [
        OptionInputs(option_type, s, s * m, vol, t, rd, rf)
        for option_type, m, vol, t, rd, rf in itertools.product(
            OptionType,
            (0.6, 0.85, 1.0, 1.15, 1.5),
            (0.08, 0.25, 0.7),
            (0.05, 0.5, 2.0, 7.0),
            (-0.01, 0.0, 0.045),
            foreign_rates,
        )
    ]


@pytest.fixture(params=list(PRICERS))
def model(request: pytest.FixtureRequest) -> str:
    return request.param
