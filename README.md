# QuantKernel

QuantKernel is a derivatives pricing and risk library written in C++20 and Python. It focuses on FX and commodity options. The pricing models are implemented from scratch, and QuantLib is used only to check the numbers.

It's a learning and portfolio project, not trading software. Any market numbers in the examples are made up.

## Why

The running example is a Canadian airline that needs to buy jet fuel in six months. Fuel is priced in US dollars, so the airline gets hurt if oil goes up and also if the Canadian dollar weakens. A bank could sell it options on crude oil futures and on USD/CAD to protect against both. QuantKernel is meant to answer the bank's questions: what are those options worth, how sensitive are they to the market, and eventually, what's the best hedge.

Crude oil isn't jet fuel, so even a perfect crude hedge leaves some basis risk. That will be quantified once the hedging part exists.

## What works so far

- Black-Scholes, Garman-Kohlhagen (FX options) and Black-76 (options on futures), written from scratch in C++
- FX forward rates from covered interest parity, and the value of an existing forward
- Greeks: delta, gamma, vega, theta, and separate domestic and foreign rho for FX
- Finite-difference Greeks, used to check the analytical ones
- Monte Carlo pricing with a seeded random number generator written from scratch, reporting standard errors and confidence intervals
- Implied volatility by bisection and Newton's method, with explicit results for prices that break no-arbitrage bounds or barely depend on volatility
- A separate pure-Python version of every model, written independently of the C++ code so the two can check each other
- Typed contracts for FX options, futures options and FX forwards, valued with long/short, contract size and settlement currency
- Domain checks that raise a structured error saying which field was wrong and why

## How it's checked

Getting the maths right matters more than anything else here, so a lot of the work has gone into testing:

- Both the C++ and Python versions are compared against QuantLib on 1,080 fixed cases, and the Python version on another 1,800 random contracts. Prices and Greeks agree to about 1e-10 relative error.
- Both versions are also checked against 50-digit mpmath calculations, where they agree to 1e-12, and the C++ and Python engines are compared directly on 3,000 random contracts.
- Put-call parity, no-arbitrage bounds, zero volatility, options at expiry, negative rates and nonsense inputs all have their own tests.
- Implied volatility round trips recover the original volatility to 1e-8 or better whenever the price actually pins it down, and agree with QuantLib's solver.
- Monte Carlo prices are checked against the exact formulas over 1,000 different seeds: about 95% of the 95% confidence intervals contain the exact price, and the error shrinks like 1/√N as it should.
- The analytical Greeks match finite differences. The [bump-size study](docs/validation/greeks_bump_study.csv) shows the usual trade-off: the error shrinks with smaller bumps until floating-point round-off takes over.

Right now that's 118 C++ tests and 1,117 Python tests, all passing. The C++ code is also built with `-Werror`, clang-tidy, and Address and UndefinedBehavior sanitizers.

## Running it

You need a C++20 compiler (tested with Apple clang 15) and Python 3.12. Everything else, including CMake, goes into a local virtualenv:

```bash
make setup
make test
```

Other useful targets are `make lint`, `make tidy`, `make bench`, `make bench-record` and `make cpp-ubsan`.

If you'd rather not use Make:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install -e "reference[validation]"
export PATH="$PWD/.venv/bin:$PATH"

cd cpp-engine
cmake --preset release && cmake --build --preset release && ctest --preset release
cd ../reference && pytest
```

## Example

Pricing a six-month USD/CAD call with spot 1.39, strike 1.40, 12% vol, 3% CAD rates and 4% USD rates:

```cpp
#include "quantkernel/quantkernel.hpp"

auto engine = qk::make_engine(qk::Model::GarmanKohlhagen);

qk::OptionInputs call{
    .type = qk::OptionType::Call,
    .underlying = 1.39,
    .strike = 1.40,
    .volatility = 0.12,
    .time_to_expiry = 0.5,
    .domestic_rate = 0.03,
    .foreign_rate = 0.04,
};

qk::PricingResult result = engine->price(call);
qk::PositionValuation position = qk::scale_to_position(result, 100'000.0, 1.0);
```

That comes to about 0.0385 CAD per US dollar, or 3,852.57 CAD on 100,000 USD, with a delta of 0.45. On an M2 Pro one price with all Greeks takes about 35 ns ([benchmark data](docs/benchmarks/pricing_darwin_arm64.json)).

The [first notebook](notebooks/pricing_validation/01_reference_models.ipynb) goes through the same example in Python. It also covers a WTI futures option and compares the results with QuantLib. There are also notebooks on [Greeks](notebooks/pricing_validation/02_greeks_sensitivity.ipynb) and on [implied volatility](notebooks/pricing_validation/03_implied_volatility.ipynb), including a made-up volatility smile, and on [Monte Carlo convergence](notebooks/pricing_validation/04_monte_carlo_convergence.ipynb).

## What's next

1. Faster Monte Carlo: variance reduction and multithreading
2. Python bindings and a small API
3. Market data and portfolios
4. VaR, Expected Shortfall and stress tests
5. The airline hedge optimiser
6. Running simulations across multiple workers
7. A frontend

## License

MIT. QuantLib, GoogleTest, NumPy and the other dependencies have their own licenses.
