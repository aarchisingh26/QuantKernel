from __future__ import annotations

from quantkernel_ref.normal import norm_ppf

MASK64 = (1 << 64) - 1
UNIFORM_SCALE = 2.0**-53


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & MASK64


class SplitMix64:
    def __init__(self, seed: int) -> None:
        if not 0 <= seed <= MASK64:
            raise ValueError("SplitMix64: seed must be an unsigned 64-bit integer")
        self.state = seed

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)


class Xoshiro256StarStar:
    def __init__(self, seed: int) -> None:
        mixer = SplitMix64(seed)
        self.state = [mixer.next() for _ in range(4)]

    @classmethod
    def from_state(cls, state: list[int]) -> Xoshiro256StarStar:
        if len(state) != 4 or not any(state):
            raise ValueError("Xoshiro256StarStar: state must be four words, not all zero")
        generator = cls.__new__(cls)
        generator.state = [s & MASK64 for s in state]
        return generator

    def next(self) -> int:
        s = self.state
        result = (_rotl((s[1] * 5) & MASK64, 7) * 9) & MASK64
        t = (s[1] << 17) & MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 45)
        return result

    def uniform(self) -> float:
        return ((self.next() >> 11) + 0.5) * UNIFORM_SCALE

    def normal(self) -> float:
        return norm_ppf(self.uniform())
