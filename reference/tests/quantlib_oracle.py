from __future__ import annotations

from dataclasses import dataclass

import QuantLib as ql

from quantkernel_ref.types import OptionInputs, OptionType

DAY_COUNT = ql.Actual365Fixed()
CALENDAR = ql.NullCalendar()
EVALUATION_DATE = ql.Date(2, ql.January, 2025)


@dataclass(frozen=True, slots=True)
class OracleResult:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho_domestic: float
    rho_foreign: float


def year_fraction(days: int) -> float:
    return DAY_COUNT.yearFraction(EVALUATION_DATE, EVALUATION_DATE + days)


def _curve(rate: float) -> ql.YieldTermStructureHandle:
    return ql.YieldTermStructureHandle(ql.FlatForward(EVALUATION_DATE, rate, DAY_COUNT))


def _vol(vol: float) -> ql.BlackVolTermStructureHandle:
    return ql.BlackVolTermStructureHandle(ql.BlackConstantVol(EVALUATION_DATE, CALENDAR, vol, DAY_COUNT))


def quantlib_price(model: str, inputs: OptionInputs, days: int) -> OracleResult:
    ql.Settings.instance().evaluationDate = EVALUATION_DATE
    spot = ql.QuoteHandle(ql.SimpleQuote(inputs.underlying))
    if model == "black_scholes":
        process = ql.BlackScholesProcess(spot, _curve(inputs.domestic_rate), _vol(inputs.volatility))
    elif model == "garman_kohlhagen":
        process = ql.GarmanKohlagenProcess(
            spot, _curve(inputs.foreign_rate), _curve(inputs.domestic_rate), _vol(inputs.volatility)
        )
    elif model == "black76":
        process = ql.BlackProcess(spot, _curve(inputs.domestic_rate), _vol(inputs.volatility))
    else:
        raise ValueError(model)

    ql_type = ql.Option.Call if inputs.option_type is OptionType.CALL else ql.Option.Put
    option = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql_type, inputs.strike), ql.EuropeanExercise(EVALUATION_DATE + days)
    )
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))

    rho_d, rho_f = option.rho(), option.dividendRho()
    if model == "black76":
        rho_d, rho_f = rho_d + rho_f, 0.0
    elif model == "black_scholes":
        rho_f = 0.0
    return OracleResult(option.NPV(), option.delta(), option.gamma(), option.vega(), option.theta(), rho_d, rho_f)
