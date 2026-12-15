"""Required tests 1-6: physics, zero-deviation, RNG, read/device noise, bounds."""

from __future__ import annotations

import numpy as np
import pytest

from memristor_ai.config import deviation_std
from memristor_ai.memristor import (
    ChipReadModel,
    MemristorNetwork,
    MemristorSpec,
    clean_forward,
    clipped_normal_moments,
    create_chip,
    create_shared_chip,
    current_ma,
    exact_read_probs,
    infer_single_shared,
    weight_map_from_weights,
)
from memristor_ai.metrics import softmax
from memristor_ai.rng import Mulberry32, derive_seed, spawn_rng


def test_1_ohms_law_example():
    # Required example: 0.1 V * 3.0 mS + 0.2 V * 1.4 mS = 0.58 mA
    i1 = current_ma(0.1, 3.0)
    i2 = current_ma(0.2, 1.4)
    assert i1 == pytest.approx(0.30, abs=1e-12)
    assert i2 == pytest.approx(0.28, abs=1e-12)
    assert i1 + i2 == pytest.approx(0.58, abs=1e-12)


def test_1b_conductance_levels_include_examples_and_64_steps():
    spec = MemristorSpec(g_min_ms=1.4, g_max_ms=3.5, levels=64)
    assert spec.step_ms == pytest.approx(2.1 / 63.0, abs=1e-15)
    # 3.0 mS is exactly level 48 and 1.4 mS is level 0.
    assert spec.level_conductance(48) == pytest.approx(3.0, abs=1e-12)
    assert spec.level_conductance(0) == pytest.approx(1.4, abs=1e-12)
    idx = spec.quantize_index(np.linspace(1.4, 3.5, 1000))
    assert idx.min() == 0 and idx.max() == 63
    assert set(np.unique(idx)).issubset(set(range(64)))
    q = spec.quantize(np.array([1.0, 1.4, 2.45, 3.499, 4.0]))
    assert np.all(q >= 1.4) and np.all(q <= 3.5)
    # Round-half-up is explicit and deterministic (tested on exact binary values).
    clean_spec = MemristorSpec(g_min_ms=0.0, g_max_ms=63.0, levels=64)
    assert clean_spec.quantize_index(np.array([0.5, 1.5, 2.5, -3.0, 100.0])).tolist() == [1, 2, 3, 0, 63]


def test_2_zero_variation_matches_quantized_forward_and_has_quantization_gap(tiny_weights, tiny_x, cfg):
    network = MemristorNetwork.from_config(tiny_weights, cfg)
    spec = network.spec
    mapped = weight_map_from_weights(tiny_weights, cfg)
    hidden = np.maximum(tiny_x @ mapped["fc1_weight"].T + mapped["fc1_bias"], 0.0)
    logits_manual = hidden @ mapped["fc2_weight"].T + mapped["fc2_bias"]
    logits_clean, probs_clean = clean_forward(network, tiny_x)
    np.testing.assert_allclose(logits_clean, logits_manual, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(probs_clean, softmax(logits_manual), atol=1e-12)

    # Quantization is actually applied, and it is the only source of difference
    # between the 0%-deviation memristor model and a float forward with mapped weights.
    raw_logits = np.maximum(tiny_x @ tiny_weights["fc1_weight"].T + tiny_weights["fc1_bias"], 0.0)
    raw_logits = raw_logits @ tiny_weights["fc2_weight"].T + tiny_weights["fc2_bias"]
    assert not np.allclose(logits_clean, raw_logits, atol=1e-6)
    max_weight_error = max(
        float(np.max(np.abs(mapped["fc1_weight"] - tiny_weights["fc1_weight"]))),
        float(np.max(np.abs(mapped["fc2_weight"] - tiny_weights["fc2_weight"]))),
    )
    step_weight = max(network.layers[0].w_ref, network.layers[1].w_ref) / (spec.levels - 1)
    # A differential pair of two 64-level conductances has a quantization step of 1 level.
    assert max_weight_error <= step_weight * 1.5 + 1e-12

    # All programmed conductances come from the configured 64 levels and stay in range.
    for layer in network.layers:
        for g in (layer.g_prog_plus, layer.g_prog_minus):
            assert g.min() >= spec.g_min_ms - 1e-12
            assert g.max() <= spec.g_max_ms + 1e-12
            idx = (g - spec.g_min_ms) / spec.step_ms
            np.testing.assert_allclose(idx, np.round(idx), atol=1e-8)
            assert idx.min() >= -1e-8 and idx.max() <= 63 + 1e-8

    # 0% deviation: device noise and read noise produce identical outputs.
    chip = create_chip(network, 0.0)
    rm = ChipReadModel(network, chip, tiny_x, 0.0)
    p1 = rm.read_probs(spawn_rng(1, "zero"))
    p2 = rm.read_probs(spawn_rng(2, "zero"))
    np.testing.assert_allclose(p1, probs_clean, atol=1e-12)
    np.testing.assert_allclose(p2, p1, atol=0.0)
    assert rm.expected_read_clipped_cells == 0.0


def test_2b_zero_variation_trained_model_quantization_gap_is_measured(cfg):
    from pathlib import Path

    from memristor_ai.common import load_baseline_network
    from memristor_ai.data import get_split
    from memristor_ai.metrics import accuracy, prediction
    from memristor_ai.model import load_model_weights, plain_float_probs

    weights_path = Path(cfg["_config_path"]).resolve().parents[1] / "artifacts" / "models.npz"
    processed = Path(cfg["_config_path"]).resolve().parents[1] / "data" / "processed" / "mnist_splits.npz"
    if not weights_path.exists() or not processed.exists():
        pytest.skip("Trained artifacts or MNIST splits are not available; run prepare-data and train first.")
    validation = get_split(cfg, "validation")
    x = validation.x()[:1000]
    y = validation.y[:1000]
    plain = prediction(plain_float_probs(load_model_weights(cfg, "plain"), x))
    net = load_baseline_network(cfg)
    _, mem_probs = clean_forward(net, x)
    mem = prediction(mem_probs)
    float_acc = accuracy(plain, y)
    mem_acc = accuracy(mem, y)
    gap_pp = (mem_acc - float_acc) * 100.0
    # Quantization gap is reported separately from noise effects.
    assert abs(gap_pp) < 2.0
    assert float_acc > 0.94 and mem_acc > 0.94


def test_3_same_seed_reproduces_and_different_seed_differs(tiny_network, tiny_x, cfg):
    seed_chip = derive_seed(cfg.seed, "test", "chip")
    seed_read = derive_seed(cfg.seed, "test", "read")
    assert seed_chip == derive_seed(cfg.seed, "test", "chip")
    assert seed_chip != derive_seed(cfg.seed, "test", "other")

    c1 = create_chip(tiny_network, 0.10, rng=spawn_rng(seed_chip), label="a")
    c2 = create_chip(tiny_network, 0.10, rng=spawn_rng(seed_chip), label="a")
    c3 = create_chip(tiny_network, 0.10, rng=spawn_rng(derive_seed(cfg.seed, "test", "chip2")), label="b")
    for l1, l2, l3 in zip(c1.layers, c2.layers, c3.layers):
        np.testing.assert_array_equal(l1.g_chip_plus, l2.g_chip_plus)
        np.testing.assert_array_equal(l1.g_chip_minus, l2.g_chip_minus)
        assert not np.array_equal(l1.g_chip_plus, l3.g_chip_plus)

    rm1 = ChipReadModel(tiny_network, c1, tiny_x, 0.05)
    rm2 = ChipReadModel(tiny_network, c2, tiny_x, 0.05)
    p1 = rm1.read_probs(spawn_rng(seed_read))
    p2 = rm2.read_probs(spawn_rng(seed_read))
    p3 = rm1.read_probs(spawn_rng(seed_read))
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(p1, p3)

    # Shared Mulberry32 parity path also reproduces exactly.
    s1 = create_shared_chip(tiny_network, 0.05, 123456)
    s2 = create_shared_chip(tiny_network, 0.05, 123456)
    r1 = infer_single_shared(tiny_network, s1, tiny_x[0], 0.05, Mulberry32(999))
    r2 = infer_single_shared(tiny_network, s2, tiny_x[0], 0.05, Mulberry32(999))
    np.testing.assert_array_equal(r1["probs"], r2["probs"])


def test_4_read_variation_is_new_each_read_and_fixed_when_zero(tiny_network, tiny_x):
    chip = create_chip(tiny_network, 0.0)
    rm = ChipReadModel(tiny_network, chip, tiny_x, 0.05)
    rng = spawn_rng(4242, "reads")
    p1 = rm.read_probs(rng)
    p2 = rm.read_probs(rng)
    p3 = rm.read_probs(rng)
    assert not np.allclose(p1, p2, atol=1e-9)
    assert not np.allclose(p2, p3, atol=1e-9)
    assert rm.expected_read_clipped_cells > 0

    # The fixed chip conductance must not change after repeated reads.
    for layer in chip.layers:
        np.testing.assert_array_equal(layer.g_chip_plus, layer.g_prog_plus)
        np.testing.assert_array_equal(layer.g_chip_minus, layer.g_prog_minus)

    # Separate shared-RNG reads differ as well.
    rng_shared = Mulberry32(2024)
    r1 = infer_single_shared(tiny_network, chip, tiny_x[0], 0.05, rng_shared)
    r2 = infer_single_shared(tiny_network, chip, tiny_x[0], 0.05, rng_shared)
    assert not np.allclose(r1["probs"], r2["probs"], atol=1e-10)

    # With read_std = 0, repeats are exactly identical.
    rm0 = ChipReadModel(tiny_network, chip, tiny_x, 0.0)
    q1 = rm0.read_probs(spawn_rng(1, "zero_read"))
    q2 = rm0.read_probs(spawn_rng(2, "zero_read"))
    np.testing.assert_array_equal(q1, q2)


def test_5_device_variation_fixed_on_chip_and_new_on_new_chip(tiny_network, tiny_x):
    chip = create_chip(tiny_network, 0.10, rng=spawn_rng(55, "chip"))
    before = [(layer.g_chip_plus.copy(), layer.g_chip_minus.copy()) for layer in chip.layers]
    rm = ChipReadModel(tiny_network, chip, tiny_x, 0.0)
    rng = spawn_rng(99, "reads")
    p1 = rm.read_probs(rng)
    p2 = rm.read_probs(rng)
    np.testing.assert_array_equal(p1, p2)  # device noise is fixed; no read noise
    for (bp, bm), layer in zip(before, chip.layers):
        np.testing.assert_array_equal(bp, layer.g_chip_plus)
        np.testing.assert_array_equal(bm, layer.g_chip_minus)

    other = create_chip(tiny_network, 0.10, rng=spawn_rng(56, "chip"))
    differs = any(
        not (np.array_equal(a.g_chip_plus, b.g_chip_plus) and np.array_equal(a.g_chip_minus, b.g_chip_minus))
        for a, b in zip(chip.layers, other.layers)
    )
    assert differs
    assert chip.clipped_cells > 0 or other.clipped_cells > 0  # 10% noise reaches endpoints/many cells
    # Same seed = identical virtual chip.
    same = create_chip(tiny_network, 0.10, rng=spawn_rng(55, "chip"))
    for a, b in zip(chip.layers, same.layers):
        np.testing.assert_array_equal(a.g_chip_plus, b.g_chip_plus)
        np.testing.assert_array_equal(a.g_chip_minus, b.g_chip_minus)
    assert chip.stats() == same.stats()


def test_6_conductance_range_and_clipping(tiny_network, tiny_weights, tiny_x, cfg):
    spec = tiny_network.spec
    for level in [0, 1, 2, 5, 10, 20]:
        read_std, device_std = deviation_std(level, "both")
        chip = create_chip(tiny_network, device_std, rng=spawn_rng(2026, "bounds", level))
        for layer in chip.layers:
            for g in (layer.g_chip_plus, layer.g_chip_minus):
                assert float(g.min()) >= spec.g_min_ms - 1e-12
                assert float(g.max()) <= spec.g_max_ms + 1e-12
        if level == 0:
            assert chip.clipped_cells == 0
        if level == 20:
            assert chip.clipped_cells > 0

    # Read noise: cell-level reference clips every read conductance into range.
    chip20 = create_chip(tiny_network, 0.0)
    res = exact_read_probs(tiny_network, chip20, tiny_x[0], 0.20, spawn_rng(77, "exact"))
    assert res["actual_read_clipped_cells"] > 0
    assert np.all(np.isfinite(res["probs"])) and res["probs"].sum() == pytest.approx(1.0)
    assert res["probs"].min() >= 0.0

    # Manual check that the clipping bounds are applied as configured.
    eps = spawn_rng(11, "manual").standard_normal(chip20.layers[0].g_chip_plus.shape) * 0.5
    raw = chip20.layers[0].g_chip_plus * (1.0 + eps)
    clipped = np.clip(raw, spec.g_min_ms, spec.g_max_ms)
    assert clipped.min() >= spec.g_min_ms and clipped.max() <= spec.g_max_ms
    assert np.any(raw != clipped)

    # Moment engine: expected clipped cell count > 0 for 20% read noise.
    rm = ChipReadModel(tiny_network, chip20, tiny_x, 0.20)
    assert rm.expected_read_clipped_cells > 0
    for layer in chip20.layers:
        for g in (layer.g_prog_plus, layer.g_prog_minus):
            mean_shift, var, p_clip = clipped_normal_moments(g, 0.20, spec.g_min_ms, spec.g_max_ms)
            assert np.all(g + mean_shift >= spec.g_min_ms - 1e-9)
            assert np.all(g + mean_shift <= spec.g_max_ms + 1e-9)
            assert np.all(var >= 0.0)
            assert np.all((p_clip >= 0.0) & (p_clip <= 1.0))
            assert np.any(p_clip > 0.0)


def test_6b_clipped_moment_formula_matches_monte_carlo(tiny_network):
    spec = tiny_network.spec
    g = np.array([spec.g_max_ms, spec.g_min_ms, 2.45, 3.3])
    sd = 0.15
    mean_shift, var, p_clip = clipped_normal_moments(g, sd, spec.g_min_ms, spec.g_max_ms)
    rng = np.random.default_rng(314159)
    samples = 400_000
    eps = rng.standard_normal((samples, len(g))) * sd
    y = np.clip(g[None, :] * (1.0 + eps), spec.g_min_ms, spec.g_max_ms)
    mc_mean = y.mean(axis=0)
    mc_var = y.var(axis=0, ddof=1)
    mc_clip = np.mean((g[None, :] * (1.0 + eps) < spec.g_min_ms) | (g[None, :] * (1.0 + eps) > spec.g_max_ms), axis=0)
    np.testing.assert_allclose(g + mean_shift, mc_mean, atol=2e-3)
    np.testing.assert_allclose(var, mc_var, rtol=0.04, atol=2e-4)
    np.testing.assert_allclose(p_clip, mc_clip, atol=3e-3)
