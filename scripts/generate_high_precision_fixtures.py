from __future__ import annotations

import argparse
import csv
import io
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


INVERSE_NORMAL_POINTS = (
    1e-300,
    1e-100,
    1e-20,
    2.0**-54,
    1e-10,
    1e-5,
    0.001,
    0.02,
    0.0749,
    0.075,
    0.0751,
    0.2,
    0.3,
    0.45,
    0.5,
    0.55,
    0.7,
    0.8,
    0.9249,
    0.925,
    0.9251,
    0.975,
    0.999,
    1.0 - 1e-5,
    1.0 - 1e-10,
    1.0 - 2.0**-53,
)


def _lower_tail_ppf(target: mp.mpf) -> mp.mpf:
    guess = -mp.sqrt(-2 * mp.log(target)) if target < mp.mpf("0.01") else mp.sqrt(2) * mp.erfinv(2 * target - 1)
    log_target = mp.log(target)
    root = mp.findroot(lambda x: mp.log(mp.ncdf(x)) - log_target, guess)
    assert abs(mp.ncdf(root) / target - 1) < mp.mpf(10) ** -40
    return root


def _ppf(p: float) -> mp.mpf:
    target = mp.mpf(p)
    if target == mp.mpf("0.5"):
        return mp.mpf(0)
    if target < mp.mpf("0.5"):
        return _lower_tail_ppf(target)
    return -_lower_tail_ppf(1 - target)


def inverse_normal_cases() -> list[dict]:
    return [{"p": p, "ppf": _fmt(_ppf(p))} for p in INVERSE_NORMAL_POINTS]


REPO_ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = REPO_ROOT / "reference" / "tests" / "fixtures" / "high_precision.json"
CPP_DATA_DIR = REPO_ROOT / "cpp-engine" / "tests" / "data"
OPTION_COLUMNS = (
    "model",
    "option_type",
    "underlying",
    "strike",
    "volatility",
    "time_to_expiry",
    "domestic_rate",
    "foreign_rate",
    "price",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho_domestic",
    "rho_foreign",
)
FORWARD_COLUMNS = (
    "spot",
    "domestic_rate",
    "foreign_rate",
    "time_to_maturity",
    "contracted_rate",
    "foreign_notional",
    "forward_rate",
    "long_present_value",
)
NORMAL_COLUMNS = ("x", "cdf", "pdf")
INVERSE_NORMAL_COLUMNS = ("p", "ppf")


def build_payload() -> dict:
    return {
        "generator": "scripts/generate_high_precision_fixtures.py",
        "mpmath_version": mp.__version__,
        "working_precision_digits": mp.mp.dps,
        "greeks_method": "mpmath.diff of the high-precision price function",
        "options": option_cases(),
        "fx_forwards": forward_cases(),
        "normal": normal_cases(),
        "inverse_normal": inverse_normal_cases(),
    }


def _csv(rows: list[dict], columns: tuple[str, ...]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in row.items()})
    return buffer.getvalue()


def cpp_documents(payload: dict) -> dict[str, str]:
    return {
        "high_precision_options.csv": _csv(payload["options"], OPTION_COLUMNS),
        "high_precision_forwards.csv": _csv(payload["fx_forwards"], FORWARD_COLUMNS),
        "high_precision_normal.csv": _csv(payload["normal"], NORMAL_COLUMNS),
        "high_precision_inverse_normal.csv": _csv(payload["inverse_normal"], INVERSE_NORMAL_COLUMNS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 50-digit mpmath fixtures for the reference models.")
    parser.add_argument("--output", type=Path, default=JSON_PATH)
    parser.add_argument("--cpp-data-dir", type=Path, default=CPP_DATA_DIR)
    args = parser.parse_args()
    payload = build_payload()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1) + "\n")
    args.cpp_data_dir.mkdir(parents=True, exist_ok=True)
    for name, text in cpp_documents(payload).items():
        (args.cpp_data_dir / name).write_text(text)
    print(f"mpmath {mp.__version__}: wrote {len(payload['options'])} option cases to {args.output} and C++ CSVs")


if __name__ == "__main__":
    main()
