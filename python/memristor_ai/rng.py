"""Deterministic random-number utilities shared by the Python engine and the web demo.

The small Mulberry32 generator is not cryptographic. It exists so that the browser
demo and Python can reproduce the same random draws for a given seed when camera-ready
parity is checked. Large experiments use NumPy's PCG64 generator seeded through
``derive_seed``; both paths are reproducible.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

_U32 = 0xFFFFFFFF


def derive_seed(master: int, *parts: Any) -> int:
    """Derive a stable 32-bit seed from a master seed and arbitrary labels."""

    text = "|".join([str(int(master)), *[str(p) for p in parts]])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


class Mulberry32:
    """32-bit Mulberry32 PRNG with Box-Muller normal draws.

    The implementation mirrors the TypeScript version in ``web/src/lib/rng.ts``.
    A normal array consumes two uniforms per pair (cos and sin terms), in order.
    """

    def __init__(self, seed: int):
        self.state = int(seed) & _U32

    def next_u32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & _U32
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & _U32
        t = (t ^ ((t + (((t ^ (t >> 7)) * (t | 61)) & _U32)) & _U32)) & _U32
        t = (t ^ (t >> 14)) & _U32
        return t

    def random(self) -> float:
        """Uniform float in [0, 1)."""

        return self.next_u32() / 4294967296.0

    def normal_array(self, shape: int | tuple[int, ...]) -> np.ndarray:
        if isinstance(shape, int):
            n = shape
            target_shape: tuple[int, ...] = (n,)
        else:
            target_shape = tuple(shape)
            n = int(np.prod(target_shape))
        out = np.empty(n, dtype=np.float64)
        two_pi = 2.0 * math.pi
        for i in range(0, n, 2):
            u1 = self.random()
            u2 = self.random()
            u1 = max(u1, 1e-12)
            radius = math.sqrt(-2.0 * math.log(u1))
            angle = two_pi * u2
            out[i] = radius * math.cos(angle)
            if i + 1 < n:
                out[i + 1] = radius * math.sin(angle)
        return out.reshape(target_shape)

    def normal(self) -> float:
        return float(self.normal_array(1)[0])


def spawn_rng(master: int, *parts: Any) -> np.random.Generator:
    """Return a fresh NumPy generator with an independent derived seed."""

    return np.random.default_rng(derive_seed(master, *parts))


def spawn_mulberry(master: int, *parts: Any) -> Mulberry32:
    return Mulberry32(derive_seed(master, *parts))
