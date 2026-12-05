import math

import numpy as np
import pytest
from scipy.stats import norm

from quantkernel_ref.normal import norm_cdf, norm_pdf


@pytest.mark.parametrize("x", np.linspace(-12.0, 12.0, 481))
def test_cdf_matches_scipy(x: float) -> None:
    expected = norm.cdf(x)
    assert norm_cdf(x) == pytest.approx(expected, rel=1e-13, abs=1e-300)


@pytest.mark.parametrize("x", np.linspace(-12.0, 12.0, 97))
def test_pdf_matches_scipy(x: float) -> None:
    assert norm_pdf(x) == pytest.approx(norm.pdf(x), rel=1e-14, abs=1e-300)


def test_deep_lower_tail_keeps_relative_accuracy() -> None:
    assert norm_cdf(-37.0) == pytest.approx(norm.cdf(-37.0), rel=1e-12)


def test_infinities() -> None:
    assert norm_cdf(math.inf) == 1.0
    assert norm_cdf(-math.inf) == 0.0
    assert norm_pdf(math.inf) == 0.0
