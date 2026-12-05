from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Callable
from pathlib import Path

import mpmath as mp

mp.mp.dps = 50
OUTPUT_DIGITS = 30

MONEYNESS = (0.5, 0.95, 1.0, 1.05, 2.0)
VOL_TIME = ((0.01, 0.25), (0.2, 1.0 / 365.0), (0.15, 1.0), (0.9, 10.0))
RATES = ((0.03, 0.04), (-0.01, 0.0))
UNDERLYINGS = {"black_scholes": 100.0, "garman_kohlhagen": 1.39, "black76": 72.5}
NORMAL_POINTS = (-38.0, -20.0, -8.5, -3.0, -1.0, -1e-8, 0.0, 0.5, 1.959963984540054, 4.0, 9.0)


def _d1_d2(log_forward_moneyness, sigma, t):
    sd = sigma * mp.sqrt(t)
    d1 = log_forward_moneyness / sd + sd / 2
    return d1, d1 - sd


def black_scholes(call: bool, s, k, sigma, t, rd, rf):
    d1, d2 = _d1_d2(mp.log(s / k) + rd * t, sigma, t)
    if call:
        return s * mp.ncdf(d1) - k * mp.exp(-rd * t) * mp.ncdf(d2)
    return k * mp.exp(-rd * t) * mp.ncdf(-d2) - s * mp.ncdf(-d1)


def garman_kohlhagen(call: bool, s, k, sigma, t, rd, rf):
    d1, d2 = _d1_d2(mp.log(s / k) + (rd - rf) * t, sigma, t)
    if call:
        return s * mp.exp(-rf * t) * mp.ncdf(d1) - k * mp.exp(-rd * t) * mp.ncdf(d2)
    return k * mp.exp(-rd * t) * mp.ncdf(-d2) - s * mp.exp(-rf * t) * mp.ncdf(-d1)


def black76(call: bool, f, k, sigma, t, rd, rf):
    d1, d2 = _d1_d2(mp.log(f / k), sigma, t)
    if call:
        return mp.exp(-rd * t) * (f * mp.ncdf(d1) - k * mp.ncdf(d2))
    return mp.exp(-rd * t) * (k * mp.ncdf(-d2) - f * mp.ncdf(-d1))


MODELS: dict[str, Callable] = {
    "black_scholes": black_scholes,
    "garman_kohlhagen": garman_kohlhagen,
    "black76": black76,
}


def _fmt(x) -> str:
    return mp.nstr(x, OUTPUT_DIGITS, strip_zeros=False)


def option_case(model: str, call: bool, s: float, k: float, sigma: float, t: float, rd: float, rf: float) -> dict:
    f = MODELS[model]
    args = [mp.mpf(v) for v in (s, k, sigma, t, rd, rf)]

    def v(*xs):
        return f(call, *xs)

    def partial(index: int, order: int = 1):
        def g(x):
            shifted = list(args)
            shifted[index] = x
            return v(*shifted)

        return mp.diff(g, args[index], order)

    return {
        "model": model,
        "option_type": "call" if call else "put",
        "underlying": s,
        "strike": k,
        "volatility": sigma,
        "time_to_expiry": t,
        "domestic_rate": rd,
        "foreign_rate": rf,
        "price": _fmt(v(*args)),
        "delta": _fmt(partial(0)),
        "gamma": _fmt(partial(0, 2)),
        "vega": _fmt(partial(2)),
        "theta": _fmt(-partial(3)),
        "rho_domestic": _fmt(partial(4)),
        "rho_foreign": _fmt(partial(5) if model == "garman_kohlhagen" else mp.mpf(0)),
    }


def option_cases() -> list[dict]:
    cases = []
    for model, s in UNDERLYINGS.items():
        for call, m, (sigma, t), (rd, rf) in itertools.product((True, False), MONEYNESS, VOL_TIME, RATES):
            foreign = rf if model == "garman_kohlhagen" else 0.0
            cases.append(option_case(model, call, s, round(s * m, 6), sigma, t, rd, foreign))
    return cases


def forward_cases() -> list[dict]:
    cases = []
    for s, rd, rf, t, k, notional in (
        (1.39, 0.03, 0.04, 0.5, 1.40, 100_000.0),
        (1.41, 0.03, 0.04, 0.25, 1.38, 1_000_000.0),
        (0.92, -0.005, 0.045, 2.0, 0.95, 250_000.0),
        (149.5, 0.001, 0.05, 1.0, 140.0, 1_000_000.0),
    ):
        ms, mrd, mrf, mt, mk = (mp.mpf(x) for x in (s, rd, rf, t, k))
        fwd = ms * mp.exp((mrd - mrf) * mt)
        pv = mp.mpf(notional) * (fwd - mk) * mp.exp(-mrd * mt)
        cases.append(
            {
                "spot": s,
                "domestic_rate": rd,
                "foreign_rate": rf,
                "time_to_maturity": t,
                "contracted_rate": k,
                "foreign_notional": notional,
                "forward_rate": _fmt(fwd),
                "long_present_value": _fmt(pv),
            }
        )
    return cases


def normal_cases() -> list[dict]:
    return [{"x": x, "cdf": _fmt(mp.ncdf(mp.mpf(x))), "pdf": _fmt(mp.npdf(mp.mpf(x)))} for x in NORMAL_POINTS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 50-digit mpmath fixtures for the reference models.")
    default = Path(__file__).resolve().parents[1] / "reference" / "tests" / "fixtures" / "high_precision.json"
    parser.add_argument("--output", type=Path, default=default)
    args = parser.parse_args()
    payload = {
        "generator": "scripts/generate_high_precision_fixtures.py",
        "mpmath_version": mp.__version__,
        "working_precision_digits": mp.mp.dps,
        "greeks_method": "mpmath.diff of the high-precision price function",
        "options": option_cases(),
        "fx_forwards": forward_cases(),
        "normal": normal_cases(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"mpmath {mp.__version__}: wrote {len(payload['options'])} option cases to {args.output}")


if __name__ == "__main__":
    main()
