"""Memristor conductance mapping, differential-pair weights and noise models.

Units
-----
Voltage: V, conductance: mS, current: mA.  I[mA] = V[V] * G[mS].

Weight mapping (per layer)
--------------------------
W_ref = max(|W_layer|)
r = clip(W / W_ref, -1, 1)
G_plus_target  = G_min + (1 + r) / 2 * (G_max - G_min)
G_minus_target = G_min + (1 - r) / 2 * (G_max - G_min)
G_prog = quantize_64(clip(target, G_min, G_max))

At readout the normalized differential conductance is
(G_plus - G_minus) / (G_max - G_min) * W_ref,
so an ideal pair with no noise and no quantization returns the original weight.
Biases are added digitally after the crossbar readout (documented assumption).

Noise
-----
Device-to-device: eps_device is drawn per cell once per chip and kept fixed.
Read: eps_read is drawn fresh for every read.
Both are multiplicative relative standard deviations. Values are clipped to
[G_min, G_max] at every physical step.

Large experiments use an exact-in-distribution Gaussian reduction of read noise:
the clipped-normal mean and variance of every cell are propagated to each
preactivation. The original cell-level sampler is kept as ``exact_read_probs``
for validation and tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import ndtr

from .config import Config
from .metrics import softmax, top2_from_probs
from .rng import Mulberry32

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def current_ma(voltage_v: float, conductance_ms: float) -> float:
    """Ohm's law in the project's unit convention: V * mS = mA."""

    return float(voltage_v) * float(conductance_ms)


@dataclass(frozen=True)
class MemristorSpec:
    g_min_ms: float
    g_max_ms: float
    levels: int

    @classmethod
    def from_config(cls, cfg: Config) -> "MemristorSpec":
        return cls(
            g_min_ms=float(cfg.memristor.g_min_ms),
            g_max_ms=float(cfg.memristor.g_max_ms),
            levels=int(cfg.memristor.quantization_levels),
        )

    @property
    def span_ms(self) -> float:
        return self.g_max_ms - self.g_min_ms

    @property
    def step_ms(self) -> float:
        return self.span_ms / float(self.levels - 1)

    def level_conductance(self, index: np.ndarray | int) -> np.ndarray | float:
        return self.g_min_ms + np.asarray(index) * self.step_ms

    def quantize(self, g: np.ndarray | float) -> np.ndarray:
        """Round half up to the nearest of ``levels`` levels, then clip."""

        g_arr = np.asarray(g, dtype=np.float64)
        raw_index = np.floor((g_arr - self.g_min_ms) / self.step_ms + 0.5)
        idx = np.clip(raw_index, 0, self.levels - 1)
        return self.g_min_ms + idx * self.step_ms

    def quantize_index(self, g: np.ndarray | float) -> np.ndarray:
        g_arr = np.asarray(g, dtype=np.float64)
        raw_index = np.floor((g_arr - self.g_min_ms) / self.step_ms + 0.5)
        return np.clip(raw_index, 0, self.levels - 1).astype(np.int64)


def _draw_normal(rng: Any, shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(rng, Mulberry32):
        return rng.normal_array(shape)
    return np.asarray(rng.standard_normal(shape), dtype=np.float64)


@dataclass
class LayerDeviceState:
    name: str
    w_ref: float
    g_prog_plus: np.ndarray
    g_prog_minus: np.ndarray
    g_chip_plus: np.ndarray
    g_chip_minus: np.ndarray
    bias: np.ndarray
    program_clipped: int = 0
    device_clipped: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self.g_prog_plus.shape

    @property
    def n_cells(self) -> int:
        return int(self.g_prog_plus.size + self.g_prog_minus.size)

    def copy(self) -> "LayerDeviceState":
        return LayerDeviceState(
            name=self.name,
            w_ref=self.w_ref,
            g_prog_plus=self.g_prog_plus.copy(),
            g_prog_minus=self.g_prog_minus.copy(),
            g_chip_plus=self.g_chip_plus.copy(),
            g_chip_minus=self.g_chip_minus.copy(),
            bias=self.bias.copy(),
            program_clipped=self.program_clipped,
            device_clipped=self.device_clipped,
        )


def program_layer(
    name: str,
    weight: np.ndarray,
    bias: np.ndarray,
    spec: MemristorSpec,
) -> LayerDeviceState:
    w = np.asarray(weight, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64).reshape(-1)
    max_abs = float(np.max(np.abs(w))) if w.size else 0.0
    w_ref = max_abs if max_abs > 1e-12 else 1.0
    r = np.clip(w / w_ref, -1.0, 1.0)

    plus_target = spec.g_min_ms + ((1.0 + r) / 2.0) * spec.span_ms
    minus_target = spec.g_min_ms + ((1.0 - r) / 2.0) * spec.span_ms
    program_clipped = int(np.sum((plus_target < spec.g_min_ms) | (plus_target > spec.g_max_ms)))
    program_clipped += int(np.sum((minus_target < spec.g_min_ms) | (minus_target > spec.g_max_ms)))
    plus_clipped = np.clip(plus_target, spec.g_min_ms, spec.g_max_ms)
    minus_clipped = np.clip(minus_target, spec.g_min_ms, spec.g_max_ms)
    g_plus = spec.quantize(plus_clipped)
    g_minus = spec.quantize(minus_clipped)
    return LayerDeviceState(
        name=name,
        w_ref=w_ref,
        g_prog_plus=g_plus,
        g_prog_minus=g_minus,
        g_chip_plus=g_plus.copy(),
        g_chip_minus=g_minus.copy(),
        bias=b,
        program_clipped=program_clipped,
        device_clipped=0,
    )


class MemristorNetwork:
    """A programmed pair-of-memristors implementation of the 784-128-10 MLP."""

    def __init__(self, weights: dict[str, np.ndarray], spec: MemristorSpec):
        self.spec = spec
        self.weights = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}
        self.layers: list[LayerDeviceState] = [
            program_layer("fc1", self.weights["fc1_weight"], self.weights["fc1_bias"], spec),
            program_layer("fc2", self.weights["fc2_weight"], self.weights["fc2_bias"], spec),
        ]
        self.n_cells = sum(layer.n_cells for layer in self.layers)

    @classmethod
    def from_config(cls, weights: dict[str, np.ndarray], cfg: Config) -> "MemristorNetwork":
        return cls(weights, MemristorSpec.from_config(cfg))

    def programmed_summary(self) -> dict[str, Any]:
        return {
            "layers": [
                {
                    "name": layer.name,
                    "shape": list(layer.shape),
                    "w_ref": layer.w_ref,
                    "program_clipped_cells": layer.program_clipped,
                    "g_prog_min_ms": float(min(layer.g_prog_plus.min(), layer.g_prog_minus.min())),
                    "g_prog_max_ms": float(max(layer.g_prog_plus.max(), layer.g_prog_minus.max())),
                }
                for layer in self.layers
            ],
            "total_cells": self.n_cells,
            "spec": {
                "g_min_ms": self.spec.g_min_ms,
                "g_max_ms": self.spec.g_max_ms,
                "levels": self.spec.levels,
                "step_ms": self.spec.step_ms,
            },
        }


@dataclass
class MemristorChip:
    layers: list[LayerDeviceState]
    device_std: float
    seed_label: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def clipped_cells(self) -> int:
        return int(sum(layer.device_clipped for layer in self.layers))

    @property
    def total_cells(self) -> int:
        return int(sum(layer.n_cells for layer in self.layers))

    def stats(self) -> dict[str, Any]:
        offsets: list[np.ndarray] = []
        for layer in self.layers:
            offsets.append((layer.g_chip_plus - layer.g_prog_plus) / layer.g_prog_plus * 100.0)
            offsets.append((layer.g_chip_minus - layer.g_prog_minus) / layer.g_prog_minus * 100.0)
        all_offsets = np.concatenate([o.ravel() for o in offsets])
        if self.device_std > 0:
            effective_offsets = all_offsets[(all_offsets != 0.0)]
            if effective_offsets.size == 0:
                effective_offsets = all_offsets
        else:
            effective_offsets = np.zeros(1)
        return {
            "device_std_pct": round(self.device_std * 100.0, 4),
            "total_cells": self.total_cells,
            "device_clipped_cells": self.clipped_cells,
            "device_clipped_pct": round(100.0 * self.clipped_cells / max(self.total_cells, 1), 4),
            "realized_offset_mean_pct": round(float(np.mean(all_offsets)), 4),
            "realized_offset_sd_pct": round(float(np.std(all_offsets)), 4),
            "realized_nonzero_sd_pct": round(float(np.std(effective_offsets)), 4),
            "realized_abs_offset_mean_pct": round(float(np.mean(np.abs(all_offsets))), 4),
        }


def create_chip(network: MemristorNetwork, device_std: float, rng: Any | None = None, label: str = "") -> MemristorChip:
    """Create one virtual chip. Device noise is drawn per cell and then fixed."""

    spec = network.spec
    lo, hi = spec.g_min_ms, spec.g_max_ms
    layers: list[LayerDeviceState] = []
    for base in network.layers:
        layer = base.copy()
        layer.device_clipped = 0
        if device_std > 0.0:
            if rng is None:
                raise ValueError("rng is required when device_std > 0")
            eps_plus = _draw_normal(rng, layer.g_prog_plus.shape) * device_std
            eps_minus = _draw_normal(rng, layer.g_prog_minus.shape) * device_std
            raw_plus = layer.g_prog_plus * (1.0 + eps_plus)
            raw_minus = layer.g_prog_minus * (1.0 + eps_minus)
            clipped = int(np.sum((raw_plus < lo) | (raw_plus > hi)))
            clipped += int(np.sum((raw_minus < lo) | (raw_minus > hi)))
            layer.g_chip_plus = np.clip(raw_plus, lo, hi)
            layer.g_chip_minus = np.clip(raw_minus, lo, hi)
            layer.device_clipped = clipped
        layers.append(layer)
    return MemristorChip(layers=layers, device_std=float(device_std), seed_label=label)


def clipped_normal_moments(
    g: np.ndarray, sd: float, lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moments of clip(g * (1 + eps), lo, hi) for eps ~ Normal(0, sd^2).

    Returns (mean_shift, variance, clip_probability).
    """

    g_arr = np.asarray(g, dtype=np.float64)
    if sd <= 0.0:
        zeros = np.zeros_like(g_arr)
        return zeros, zeros, zeros
    l = lo / g_arr
    u = hi / g_arr
    a = (l - 1.0) / sd
    b = (u - 1.0) / sd
    phi_a = ndtr(a)
    phi_b = ndtr(b)
    pdf_a = _INV_SQRT_2PI * np.exp(-0.5 * a * a)
    pdf_b = _INV_SQRT_2PI * np.exp(-0.5 * b * b)
    delta = phi_b - phi_a
    p_clip = phi_a + (1.0 - phi_b)
    # E[clip(X)] and E[clip(X)^2] for X ~ N(1, sd^2) clipped to [l, u].
    ex = l * phi_a + u * (1.0 - phi_b) + delta + sd * (pdf_a - pdf_b)
    ex2 = (
        l * l * phi_a
        + u * u * (1.0 - phi_b)
        + delta
        + 2.0 * sd * (pdf_a - pdf_b)
        + sd * sd * (delta + a * pdf_a - b * pdf_b)
    )
    mean_y = g_arr * ex
    second_y = g_arr * g_arr * ex2
    mean_shift = mean_y - g_arr
    variance = np.maximum(second_y - mean_y * mean_y, 0.0)
    return mean_shift, variance, p_clip


@dataclass
class LayerReadMoments:
    weight_eff: np.ndarray  # (out, in), weight units
    mean_coeff: np.ndarray  # (out, in), weight units per unit input
    var_coeff: np.ndarray  # (out, in), weight^2 per unit input^2
    expected_clipped_cells: float


def layer_read_moments(layer: LayerDeviceState, read_std: float, spec: MemristorSpec) -> LayerReadMoments:
    c = layer.w_ref / spec.span_ms
    weight_eff = c * (layer.g_chip_plus - layer.g_chip_minus)
    if read_std <= 0.0:
        zeros = np.zeros_like(weight_eff)
        return LayerReadMoments(weight_eff, zeros, zeros, 0.0)
    mean_p, var_p, clip_p = clipped_normal_moments(layer.g_chip_plus, read_std, spec.g_min_ms, spec.g_max_ms)
    mean_m, var_m, clip_m = clipped_normal_moments(layer.g_chip_minus, read_std, spec.g_min_ms, spec.g_max_ms)
    return LayerReadMoments(
        weight_eff=weight_eff,
        mean_coeff=c * (mean_p - mean_m),
        var_coeff=c * c * (var_p + var_m),
        expected_clipped_cells=float(np.sum(clip_p) + np.sum(clip_m)),
    )


def _prepare_layer_input(
    x: np.ndarray,
    x_sq: np.ndarray | None,
    layer: LayerDeviceState,
    moments: LayerReadMoments,
    read_std: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    base = x @ moments.weight_eff.T + layer.bias
    if read_std <= 0.0:
        return base, None, None
    if x_sq is None:
        x_sq = x * x
    mean_shift = x @ moments.mean_coeff.T
    variance = x_sq @ moments.var_coeff.T
    std = np.sqrt(np.maximum(variance, 0.0))
    return base, mean_shift, std


class ChipReadModel:
    """Fast moment-matched read engine for one chip and a batch of images.

    Layer-1 linear maps are precomputed once per chip/read condition. Each call
    to ``read_probs`` draws fresh preactivation noise for both layers, so repeated
    reads have new read variation and independent images do not share noise.
    """

    def __init__(self, network: MemristorNetwork, chip: MemristorChip, x: np.ndarray, read_std: float):
        self.network = network
        self.chip = chip
        self.spec = network.spec
        self.read_std = float(read_std)
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if x_arr.ndim != 2:
            raise ValueError("x must be (N, 784) or (784,)")
        self.x = x_arr
        self.x_sq = self.x * self.x
        self.layer1_moments = layer_read_moments(chip.layers[0], self.read_std, self.spec)
        self.layer2_moments = layer_read_moments(chip.layers[1], self.read_std, self.spec)
        self.expected_read_clipped_cells = float(
            self.layer1_moments.expected_clipped_cells + self.layer2_moments.expected_clipped_cells
        )
        self._cache1 = _prepare_layer_input(
            self.x, self.x_sq, chip.layers[0], self.layer1_moments, self.read_std
        )

    @property
    def n_images(self) -> int:
        return int(self.x.shape[0])

    def read_probs(self, rng: Any) -> np.ndarray:
        base1, mean1, std1 = self._cache1
        if self.read_std > 0.0:
            noise1 = _draw_normal(rng, base1.shape) * std1
            z1 = base1 + mean1 + noise1
        else:
            z1 = base1
        hidden = np.maximum(z1, 0.0)
        base2, mean2, std2 = _prepare_layer_input(
            hidden, None, self.chip.layers[1], self.layer2_moments, self.read_std
        )
        if self.read_std > 0.0:
            noise2 = _draw_normal(rng, base2.shape) * std2
            z2 = base2 + mean2 + noise2
        else:
            z2 = base2
        return softmax(z2, axis=-1)

    def read_with_logits(self, rng: Any) -> tuple[np.ndarray, np.ndarray]:
        base1, mean1, std1 = self._cache1
        if self.read_std > 0.0:
            z1 = base1 + mean1 + _draw_normal(rng, base1.shape) * std1
        else:
            z1 = base1
        hidden = np.maximum(z1, 0.0)
        base2, mean2, std2 = _prepare_layer_input(
            hidden, None, self.chip.layers[1], self.layer2_moments, self.read_std
        )
        if self.read_std > 0.0:
            z2 = base2 + mean2 + _draw_normal(rng, base2.shape) * std2
        else:
            z2 = base2
        return z2, softmax(z2, axis=-1)


def clean_forward(network: MemristorNetwork, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic forward pass using quantized programmed conductances (0% noise)."""

    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)
    spec = network.spec
    z = x_arr
    for layer in network.layers:
        w_eff = (layer.w_ref / spec.span_ms) * (layer.g_prog_plus - layer.g_prog_minus)
        z = z @ w_eff.T + layer.bias
        if layer.name != "fc2":
            z = np.maximum(z, 0.0)
    return z, softmax(z, axis=-1)


def infer_single_shared(
    network: MemristorNetwork,
    chip: MemristorChip,
    x_flat: np.ndarray,
    read_std: float,
    rng: Mulberry32 | Any,
    *,
    return_logits: bool = True,
) -> dict[str, Any]:
    """Infer one 784-vector. With ``read_std > 0`` draws 128 then 10 normals.

    This draw order matches ``web/src/lib/memristor.ts`` for parity tests.
    """

    model = ChipReadModel(network, chip, np.asarray(x_flat, dtype=np.float64).reshape(1, -1), read_std)
    logits, probs = model.read_with_logits(rng)
    p = probs[0]
    top = top2_from_probs(p)
    out: dict[str, Any] = {
        "probs": p,
        "top1": int(top["top1"]),
        "top2": int(top["top2"]),
        "s1": float(top["s1"]),
        "s2": float(top["s2"]),
        "margin": float(top["margin"]),
        "expected_read_clipped_cells": model.expected_read_clipped_cells,
    }
    if return_logits:
        out["logits"] = logits[0]
    return out


def create_shared_chip(network: MemristorNetwork, device_std: float, seed: int) -> MemristorChip:
    rng = Mulberry32(seed)
    return create_chip(network, device_std, rng=rng, label=f"shared:{seed}")


def exact_read_probs(
    network: MemristorNetwork,
    chip: MemristorChip,
    x: np.ndarray,
    read_std: float,
    rng: Any,
) -> dict[str, Any]:
    """Cell-level read-noise reference engine.

    Draws a fresh epsilon for every memristor cell in every layer, clips to the
    physical range and counts real clipped cells. Intended for single images
    (784-vector) or small batches; large experiments use ChipReadModel.
    """

    spec = network.spec
    lo, hi = spec.g_min_ms, spec.g_max_ms
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)
    z = x_arr
    clipped_total = 0
    for index, layer in enumerate(chip.layers):
        c = layer.w_ref / spec.span_ms
        if read_std > 0.0:
            # One independent read realization for this call, per cell.
            eps_plus = _draw_normal(rng, layer.g_chip_plus.shape) * read_std
            eps_minus = _draw_normal(rng, layer.g_chip_minus.shape) * read_std
            raw_plus = layer.g_chip_plus * (1.0 + eps_plus)
            raw_minus = layer.g_chip_minus * (1.0 + eps_minus)
            clipped_total += int(np.sum((raw_plus < lo) | (raw_plus > hi)))
            clipped_total += int(np.sum((raw_minus < lo) | (raw_minus > hi)))
            g_plus = np.clip(raw_plus, lo, hi)
            g_minus = np.clip(raw_minus, lo, hi)
        else:
            g_plus = layer.g_chip_plus
            g_minus = layer.g_chip_minus
        w_eff = c * (g_plus - g_minus)
        z = z @ w_eff.T + layer.bias
        if index == 0:
            z = np.maximum(z, 0.0)
    probs = softmax(z, axis=-1)
    top = top2_from_probs(probs[0])
    return {
        "logits": z[0],
        "probs": probs[0],
        "top1": int(top["top1"]),
        "margin": float(top["margin"]),
        "actual_read_clipped_cells": int(clipped_total),
    }


def weight_map_from_weights(weights: dict[str, np.ndarray], cfg: Config) -> dict[str, np.ndarray]:
    """Round-trip weights through the quantized conductance map (no noise)."""

    network = MemristorNetwork.from_config(weights, cfg)
    spec = network.spec
    out: dict[str, np.ndarray] = {}
    for layer in network.layers:
        w_eff = (layer.w_ref / spec.span_ms) * (layer.g_prog_plus - layer.g_prog_minus)
        out[f"{layer.name}_weight"] = w_eff
        out[f"{layer.name}_bias"] = layer.bias.copy()
    return out
