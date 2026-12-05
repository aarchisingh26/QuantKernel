from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import QuantLib as ql

DAY_COUNT = ql.Actual365Fixed()
CALENDAR = ql.NullCalendar()
EVALUATION_DATE = ql.Date(2, ql.January, 2025)

MONEYNESS = (0.7, 0.9, 1.0, 1.1, 1.3)
VOLATILITIES = (0.05, 0.20, 0.60)
EXPIRY_DAYS = (7, 91, 365, 1825)
RATE_PAIRS = ((0.03, 0.04), (-0.005, 0.02), (0.05, -0.01))
OPTION_TYPES = (("call", ql.Option.Call), ("put", ql.Option.Put))
UNDERLYINGS = {"black_scholes": 100.0, "garman_kohlhagen": 1.39, "black76": 72.5}

FIELDS = (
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


def flat_curve(rate: float) -> ql.YieldTermStructureHandle:
    return ql.YieldTermStructureHandle(ql.FlatForward(EVALUATION_DATE, rate, DAY_COUNT))


def flat_vol(vol: float) -> ql.BlackVolTermStructureHandle:
    return ql.BlackVolTermStructureHandle(ql.BlackConstantVol(EVALUATION_DATE, CALENDAR, vol, DAY_COUNT))


def build_process(model: str, underlying: float, vol: float, rd: float, rf: float):
    spot = ql.QuoteHandle(ql.SimpleQuote(underlying))
    if model == "black_scholes":
        return ql.BlackScholesProcess(spot, flat_curve(rd), flat_vol(vol))
    if model == "garman_kohlhagen":
        return ql.GarmanKohlagenProcess(spot, flat_curve(rf), flat_curve(rd), flat_vol(vol))
    if model == "black76":
        return ql.BlackProcess(spot, flat_curve(rd), flat_vol(vol))
    raise ValueError(model)


def quantlib_row(
    model: str, type_name: str, ql_type: int, strike: float, vol: float, days: int, rd: float, rf: float
) -> dict[str, float | str]:
    underlying = UNDERLYINGS[model]
    foreign = rf if model == "garman_kohlhagen" else 0.0
    maturity = EVALUATION_DATE + days
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql_type, strike), ql.EuropeanExercise(maturity))
    option.setPricingEngine(ql.AnalyticEuropeanEngine(build_process(model, underlying, vol, rd, foreign)))

    rho_domestic = option.rho()
    rho_foreign = option.dividendRho()
    if model == "black76":
        rho_domestic += rho_foreign
        rho_foreign = 0.0
    elif model == "black_scholes":
        rho_foreign = 0.0

    return {
        "model": model,
        "option_type": type_name,
        "underlying": underlying,
        "strike": strike,
        "volatility": vol,
        "time_to_expiry": DAY_COUNT.yearFraction(EVALUATION_DATE, maturity),
        "domestic_rate": rd,
        "foreign_rate": foreign,
        "price": option.NPV(),
        "delta": option.delta(),
        "gamma": option.gamma(),
        "vega": option.vega(),
        "theta": option.theta(),
        "rho_domestic": rho_domestic,
        "rho_foreign": rho_foreign,
    }


def generate_rows() -> list[dict[str, float | str]]:
    ql.Settings.instance().evaluationDate = EVALUATION_DATE
    rows = []
    for model in UNDERLYINGS:
        for moneyness, vol, days, (rd, rf), (type_name, ql_type) in itertools.product(
            MONEYNESS, VOLATILITIES, EXPIRY_DAYS, RATE_PAIRS, OPTION_TYPES
        ):
            strike = round(UNDERLYINGS[model] * moneyness, 6)
            rows.append(quantlib_row(model, type_name, ql_type, strike, vol, days, rd, rf))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate QuantLib reference values for the C++ engine tests.")
    default_output = Path(__file__).resolve().parents[1] / "cpp-engine" / "tests" / "data" / "quantlib_reference.csv"
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()

    rows = generate_rows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.17g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"QuantLib {ql.__version__}: wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
