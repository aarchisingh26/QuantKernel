import math

import pytest

from quantkernel_ref import fx_forward, garman_kohlhagen
from quantkernel_ref.types import OptionInputs, OptionType


def test_covered_interest_parity() -> None:
    assert fx_forward.forward_rate(1.39, 0.03, 0.04, 0.5) == pytest.approx(1.39 * math.exp(-0.005), rel=1e-15)


def test_forward_trades_at_discount_when_foreign_rate_is_higher() -> None:
    assert fx_forward.forward_rate(1.39, 0.03, 0.04, 1.0) < 1.39
    assert fx_forward.forward_rate(1.39, 0.05, 0.04, 1.0) > 1.39


def test_long_forward_present_value() -> None:
    fwd = fx_forward.forward_rate(1.41, 0.03, 0.04, 0.25)
    pv = fx_forward.long_forward_present_value(1.41, 0.03, 0.04, 0.25, 1.38, 1_000_000.0)
    assert pv == pytest.approx(1_000_000.0 * (fwd - 1.38) * math.exp(-0.03 * 0.25), rel=1e-14)
    assert fx_forward.long_forward_present_value(1.41, 0.03, 0.04, 0.25, fwd, 1_000_000.0) == pytest.approx(
        0.0, abs=1e-9
    )


def test_call_minus_put_equals_forward_value() -> None:
    inputs = OptionInputs(OptionType.CALL, 1.39, 1.40, 0.12, 0.5, 0.03, 0.04)
    call = garman_kohlhagen.price(inputs).price
    put = garman_kohlhagen.price(inputs.with_changes(option_type=OptionType.PUT)).price
    forward_value = fx_forward.long_forward_present_value(1.39, 0.03, 0.04, 0.5, 1.40, 1.0)
    assert call - put == pytest.approx(forward_value, abs=1e-15)


@pytest.mark.parametrize("args", [(-1.0, 0.0, 0.0, 1.0), (1.3, 0.0, 0.0, -1.0), (1.3, math.nan, 0.0, 1.0)])
def test_rejects_invalid_inputs(args: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError):
        fx_forward.forward_rate(*args)
