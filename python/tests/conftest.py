import numpy as np
import pytest

from memristor_ai.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def tiny_weights():
    """Small deterministic 8 -> 12 -> 10 network for fast physical-model tests."""

    rng = np.random.default_rng(12345)
    return {
        "fc1_weight": rng.normal(0.0, 0.4, size=(12, 8)),
        "fc1_bias": rng.normal(0.0, 0.05, size=12),
        "fc2_weight": rng.normal(0.0, 0.4, size=(10, 12)),
        "fc2_bias": rng.normal(0.0, 0.05, size=10),
    }


@pytest.fixture(scope="session")
def tiny_x():
    rng = np.random.default_rng(777)
    return rng.random((5, 8))


@pytest.fixture(scope="session")
def tiny_network(tiny_weights, cfg):
    from memristor_ai.memristor import MemristorNetwork

    return MemristorNetwork.from_config(tiny_weights, cfg)
