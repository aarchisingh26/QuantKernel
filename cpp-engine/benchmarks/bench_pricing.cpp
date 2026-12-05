#include <benchmark/benchmark.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "quantkernel/quantkernel.hpp"

namespace {

qk::OptionInputs atm(qk::Model model) {
    switch (model) {
        case qk::Model::BlackScholes:
            return {.type = qk::OptionType::Call, .underlying = 100.0, .strike = 105.0, .volatility = 0.2, .time_to_expiry = 0.75, .domestic_rate = 0.04};
        case qk::Model::GarmanKohlhagen:
            return {.type = qk::OptionType::Call, .underlying = 1.39, .strike = 1.40, .volatility = 0.12, .time_to_expiry = 0.5, .domestic_rate = 0.03, .foreign_rate = 0.04};
        case qk::Model::Black76:
            return {.type = qk::OptionType::Call, .underlying = 72.5, .strike = 75.0, .volatility = 0.35, .time_to_expiry = 0.5, .domestic_rate = 0.045};
    }
    return {};
}

std::vector<qk::OptionInputs> book(qk::Model model, std::size_t n) {
    std::vector<qk::OptionInputs> out(n, atm(model));
    for (std::size_t i = 0; i < n; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(n);
        out[i].strike = out[i].underlying * std::exp(-0.5 + u);
        out[i].volatility = 0.05 + 0.5 * u;
        out[i].time_to_expiry = 0.02 + 2.0 * u;
        out[i].type = (i % 2 == 0) ? qk::OptionType::Call : qk::OptionType::Put;
    }
    return out;
}

void BM_DirectPrice(benchmark::State& state) {
    const auto model = static_cast<qk::Model>(state.range(0));
    const qk::OptionInputs in = atm(model);
    for (auto _ : state) {
        qk::PricingResult r;
        switch (model) {
            case qk::Model::BlackScholes:
                r = qk::black_scholes::price(in);
                break;
            case qk::Model::GarmanKohlhagen:
                r = qk::garman_kohlhagen::price(in);
                break;
            case qk::Model::Black76:
                r = qk::black76::price(in);
                break;
        }
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_EnginePrice(benchmark::State& state) {
    const auto model = static_cast<qk::Model>(state.range(0));
    const std::unique_ptr<qk::PricingEngine> engine = qk::make_engine(model);
    const qk::OptionInputs in = atm(model);
    for (auto _ : state) {
        qk::PricingResult r = engine->price(in);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_FiniteDifferenceGreeks(benchmark::State& state) {
    const auto model = static_cast<qk::Model>(state.range(0));
    const std::unique_ptr<qk::PricingEngine> engine = qk::make_engine(model);
    const qk::OptionInputs in = atm(model);
    for (auto _ : state) {
        qk::FiniteDifferenceGreeks r = qk::finite_difference_greeks(*engine, in);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_BatchBook(benchmark::State& state) {
    const auto model = static_cast<qk::Model>(state.range(0));
    const std::unique_ptr<qk::PricingEngine> engine = qk::make_engine(model);
    const std::vector<qk::OptionInputs> inputs = book(model, static_cast<std::size_t>(state.range(1)));
    for (auto _ : state) {
        double total = 0.0;
        for (const auto& in : inputs) {
            total += engine->price(in).price;
        }
        benchmark::DoNotOptimize(total);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(inputs.size()));
}

void BM_FxOptionContract(benchmark::State& state) {
    const qk::FxOptionContract contract{
        .pair = {.base = qk::Currency::USD, .quote = qk::Currency::CAD},
        .type = qk::OptionType::Call,
        .strike = 1.40,
        .time_to_expiry = 0.5,
        .foreign_notional = 1'000'000.0,
        .direction = qk::Direction::Long,
    };
    const qk::FxMarketData market{.spot = 1.39, .domestic_rate = 0.03, .foreign_rate = 0.04, .volatility = 0.12};
    for (auto _ : state) {
        qk::ContractValuation v = qk::value_contract(contract, market);
        benchmark::DoNotOptimize(v);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_FxForwardContract(benchmark::State& state) {
    const qk::FxForwardContract contract{
        .pair = {.base = qk::Currency::USD, .quote = qk::Currency::CAD},
        .contracted_rate = 1.38,
        .time_to_maturity = 0.25,
        .foreign_notional = 1'000'000.0,
        .direction = qk::Direction::Long,
    };
    const qk::FxMarketData market{.spot = 1.39, .domestic_rate = 0.03, .foreign_rate = 0.04, .volatility = 0.0};
    for (auto _ : state) {
        qk::ForwardValuation v = qk::value_contract(contract, market);
        benchmark::DoNotOptimize(v);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_ImpliedVolatility(benchmark::State& state) {
    const auto model = static_cast<qk::Model>(state.range(0));
    const auto method = static_cast<qk::SolverMethod>(state.range(1));
    const std::unique_ptr<qk::PricingEngine> engine = qk::make_engine(model);
    const std::vector<qk::OptionInputs> inputs = book(model, 256);
    std::vector<double> targets;
    targets.reserve(inputs.size());
    for (const auto& in : inputs) {
        targets.push_back(engine->price(in).price);
    }
    std::int64_t iterations = 0;
    for (auto _ : state) {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            qk::ImpliedVolatilityResult r = qk::implied_volatility(*engine, targets[i], inputs[i], method);
            iterations += r.iterations;
            benchmark::DoNotOptimize(r);
        }
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(inputs.size()));
    state.counters["iterations_per_solve"] = benchmark::Counter(
        static_cast<double>(iterations) / static_cast<double>(state.iterations() * static_cast<std::int64_t>(inputs.size())));
}

void solvers(benchmark::internal::Benchmark* b) {
    b->ArgNames({"model", "method"});
    for (auto m : {qk::Model::BlackScholes, qk::Model::GarmanKohlhagen, qk::Model::Black76}) {
        for (auto method : {qk::SolverMethod::Bisection, qk::SolverMethod::Newton}) {
            b->Args({static_cast<std::int64_t>(m), static_cast<std::int64_t>(method)});
        }
    }
}

void BM_Xoshiro256Uniform(benchmark::State& state) {
    qk::random::Xoshiro256StarStar generator(1);
    for (auto _ : state) {
        double u = generator.uniform();
        benchmark::DoNotOptimize(u);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_InverseNormal(benchmark::State& state) {
    qk::random::Xoshiro256StarStar generator(1);
    for (auto _ : state) {
        double z = generator.normal();
        benchmark::DoNotOptimize(z);
    }
    state.SetItemsProcessed(state.iterations());
}

void BM_MonteCarlo(benchmark::State& state) {
    const auto model = static_cast<qk::Model>(state.range(0));
    const qk::OptionInputs in = atm(model);
    const qk::MonteCarloSettings settings{
        .paths = static_cast<std::uint64_t>(state.range(1)),
        .time_steps = static_cast<std::uint32_t>(state.range(2)),
        .seed = 42,
        .confidence_level = 0.95,
    };
    for (auto _ : state) {
        qk::MonteCarloResult r = qk::monte_carlo_price(model, in, settings);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(state.iterations() * state.range(1) * state.range(2));
    state.SetLabel("items = normal draws");
}

void simulations(benchmark::internal::Benchmark* b) {
    b->ArgNames({"model", "paths", "steps"});
    for (auto m : {qk::Model::BlackScholes, qk::Model::GarmanKohlhagen, qk::Model::Black76}) {
        b->Args({static_cast<std::int64_t>(m), 1'000'000, 1});
    }
    b->Args({static_cast<std::int64_t>(qk::Model::GarmanKohlhagen), 100'000, 12});
    b->Unit(benchmark::kMillisecond);
}

void models(benchmark::internal::Benchmark* b) {
    b->ArgName("model");
    for (auto m : {qk::Model::BlackScholes, qk::Model::GarmanKohlhagen, qk::Model::Black76}) {
        b->Arg(static_cast<std::int64_t>(m));
    }
}

void books(benchmark::internal::Benchmark* b) {
    b->ArgNames({"model", "n"});
    for (auto m : {qk::Model::BlackScholes, qk::Model::GarmanKohlhagen, qk::Model::Black76}) {
        for (std::int64_t n : {1'000, 100'000}) {
            b->Args({static_cast<std::int64_t>(m), n});
        }
    }
}

}

BENCHMARK(BM_DirectPrice)->Apply(models);
BENCHMARK(BM_EnginePrice)->Apply(models);
BENCHMARK(BM_FiniteDifferenceGreeks)->Apply(models);
BENCHMARK(BM_BatchBook)->Apply(books);
BENCHMARK(BM_FxOptionContract);
BENCHMARK(BM_FxForwardContract);
BENCHMARK(BM_ImpliedVolatility)->Apply(solvers);
BENCHMARK(BM_Xoshiro256Uniform);
BENCHMARK(BM_InverseNormal);
BENCHMARK(BM_MonteCarlo)->Apply(simulations);
