#pragma once

#include <array>
#include <bit>
#include <cstdint>

#include "quantkernel/math/normal.hpp"

namespace qk::random {

class SplitMix64 {
public:
    explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

    constexpr std::uint64_t next() noexcept {
        state_ += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }

private:
    std::uint64_t state_;
};

class Xoshiro256StarStar {
public:
    using State = std::array<std::uint64_t, 4>;

    explicit constexpr Xoshiro256StarStar(std::uint64_t seed) noexcept : state_(seeded(seed)) {}

    static constexpr Xoshiro256StarStar from_state(const State& state) noexcept {
        Xoshiro256StarStar generator(0);
        generator.state_ = state;
        return generator;
    }

    constexpr std::uint64_t next() noexcept {
        const std::uint64_t result = std::rotl(state_[1] * 5U, 7) * 9U;
        const std::uint64_t t = state_[1] << 17U;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= t;
        state_[3] = std::rotl(state_[3], 45);
        return result;
    }

    constexpr double uniform() noexcept {
        constexpr double kScale = 0x1.0p-53;
        return (static_cast<double>(next() >> 11U) + 0.5) * kScale;
    }

    double normal() { return math::norm_ppf(uniform()); }

    [[nodiscard]] constexpr const State& state() const noexcept { return state_; }

private:
    static constexpr State seeded(std::uint64_t seed) noexcept {
        SplitMix64 mixer(seed);
        State state{};
        for (auto& word : state) {
            word = mixer.next();
        }
        return state;
    }

    State state_;
};

}
