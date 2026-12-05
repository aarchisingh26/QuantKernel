#include <benchmark/benchmark.h>

#include <vector>

#include "quantkernel/math/normal.hpp"

namespace {

std::vector<double> grid(std::size_t n) {
    std::vector<double> xs(n);
    for (std::size_t i = 0; i < n; ++i) {
        xs[i] = -8.0 + 16.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    }
    return xs;
}

void BM_NormCdf(benchmark::State& state) {
    const std::vector<double> xs = grid(4096);
    for (auto _ : state) {
        double sum = 0.0;
        for (double x : xs) {
            sum += qk::math::norm_cdf(x);
        }
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(xs.size()));
}

void BM_NormPdf(benchmark::State& state) {
    const std::vector<double> xs = grid(4096);
    for (auto _ : state) {
        double sum = 0.0;
        for (double x : xs) {
            sum += qk::math::norm_pdf(x);
        }
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(xs.size()));
}

}

BENCHMARK(BM_NormCdf);
BENCHMARK(BM_NormPdf);
