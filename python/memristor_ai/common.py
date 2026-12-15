"""Shared helpers for experiments: model loading, JSON output and stopping rules."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config, cfg_to_plain, ensure_dir, project_path
from .memristor import ChipReadModel, MemristorNetwork
from .metrics import top2_from_probs, voting_decision
from .model import load_model_weights


def load_baseline_network(cfg: Config) -> MemristorNetwork:
    return MemristorNetwork.from_config(load_model_weights(cfg, "plain"), cfg)


def load_robust_network(cfg: Config) -> MemristorNetwork:
    return MemristorNetwork.from_config(load_model_weights(cfg, "variation_aware"), cfg)


def to_json_safe(value: Any) -> Any:
    """Recursively convert NumPy/NaN values into strict JSON-safe Python values."""

    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if not np.isfinite(f) else f
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: str | Path, payload: Any, *, indent: int | None = 2) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(to_json_safe(payload), fh, ensure_ascii=False, indent=indent, allow_nan=False)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def experiment_dir(cfg: Config, name: str, *, create: bool = True) -> Path:
    path = project_path(cfg, "results_dir") / name
    if create:
        ensure_dir(path)
    return path


def save_experiment_config(cfg: Config, directory: Path) -> None:
    write_json(directory / "config.json", cfg_to_plain(cfg))


def condition_id(mode: str, level_pct: float | int) -> str:
    level = int(level_pct) if float(level_pct).is_integer() else level_pct
    return f"{mode}_{level}"


def half_up_float(value: float, digits: int) -> float:
    if value is None or not math.isfinite(value):
        return 0.0
    return float(round(value, digits))


def simulate_stopping_rule(
    probs_reads: np.ndarray,
    threshold: float,
    max_reads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequential stopping rule over pre-generated reads.

    probs_reads shape: (K, N, 10), sequential fresh reads for N images.
    Start with one read; after each read compute the top-1 minus top-2 margin
    of the *mean* softmax probabilities over reads taken so far. Stop when
    margin > threshold; otherwise take another read until max_reads. Final
    decision = majority vote over the reads taken (ties: larger summed
    probability, then smaller digit).

    Returns (labels (N,), reads_used (N,)).
    """

    p = np.asarray(probs_reads, dtype=np.float64)
    if p.ndim != 3 or p.shape[2] != 10:
        raise ValueError("probs_reads must have shape (K, N, 10)")
    k_total = int(p.shape[0]) if max_reads is None else min(int(max_reads), int(p.shape[0]))
    p = p[:k_total]
    k_total, n, _ = p.shape
    labels = np.full(n, -1, dtype=np.int64)
    used = np.zeros(n, dtype=np.int64)
    counts = np.zeros((n, 10), dtype=np.int64)
    score_sums = np.zeros((n, 10), dtype=np.float64)
    active = np.ones(n, dtype=bool)
    for step in range(k_total):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        current = p[step, idx]  # (m, 10)
        preds = np.argmax(current, axis=1)
        counts[idx, preds] += 1
        score_sums[idx] += current
        reads_taken = step + 1
        if reads_taken >= k_total:
            labels[idx] = voting_decision(counts[idx], score_sums[idx])
            used[idx] = reads_taken
            active[idx] = False
            break
        avg = score_sums[idx] / float(reads_taken)
        margins = top2_from_probs(avg)["margin"]
        stop_mask = margins > threshold
        if np.any(stop_mask):
            stop_idx = idx[stop_mask]
            labels[stop_idx] = voting_decision(counts[stop_idx], score_sums[stop_idx])
            used[stop_idx] = reads_taken
            active[stop_idx] = False
    if np.any(active):  # pragma: no cover - loop always finalizes by k_total
        idx = np.flatnonzero(active)
        labels[idx] = voting_decision(counts[idx], score_sums[idx])
        used[idx] = k_total
    return labels, used


def counts_and_sums_from_labels(labels: np.ndarray, n_categories: int = 10) -> np.ndarray:
    n = labels.shape[0]
    out = np.zeros((n, n_categories), dtype=np.int64)
    out[np.arange(n), labels.astype(np.int64)] += 1
    return out
