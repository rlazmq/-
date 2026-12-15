"""Numerical metrics and voting rules used across experiments."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def top2_from_probs(probs: np.ndarray) -> dict[str, np.ndarray]:
    """Return top-1/top-2 indices, scores and margin (score1 - score2).

    Ties are resolved by the lower digit index (stable descending sort).
    Works for (..., 10) arrays.
    """

    p = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-p, axis=-1, kind="stable")
    top1 = order[..., 0]
    top2 = order[..., 1]
    s1 = np.take_along_axis(p, top1[..., None], axis=-1)[..., 0]
    s2 = np.take_along_axis(p, top2[..., None], axis=-1)[..., 0]
    return {"top1": top1, "top2": top2, "s1": s1, "s2": s2, "margin": s1 - s2}


def prediction(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs)
    # np.argmax returns the first index on ties, i.e. the lower digit.
    return np.argmax(p, axis=-1)


def voting_decision(counts: np.ndarray, score_sums: np.ndarray | None = None) -> np.ndarray:
    """Majority vote for a batch of count vectors.

    ``counts`` has shape (N, 10). Ties are broken by the largest summed score
    (if provided) and then by the smallest digit index.
    """

    counts = np.asarray(counts)
    max_count = np.max(counts, axis=-1, keepdims=True)
    eligible = counts == max_count
    if score_sums is not None:
        scores = np.asarray(score_sums, dtype=np.float64)
        masked = np.where(eligible, scores, -np.inf)
        return np.argmax(masked, axis=-1)
    return np.argmax(eligible, axis=-1)


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    p = np.asarray(pred)
    t = np.asarray(truth)
    if p.size == 0:
        return float("nan")
    return float(np.mean(p == t))


def judgment_flip_mask(pred_matrix: np.ndarray) -> np.ndarray:
    """Rows where repeated judgments are not all identical.

    ``pred_matrix`` has shape (N, repeats) for one chip, or (N, chips) for
    a single read per chip. For arbitrary repeats, pass an (N, R) array.
    """

    p = np.asarray(pred_matrix)
    if p.ndim != 2:
        raise ValueError("pred_matrix must be 2-D")
    return np.any(p != p[:, :1], axis=1)


def flip_rate(pred_matrix: np.ndarray) -> float:
    p = np.asarray(pred_matrix)
    if p.shape[0] == 0:
        return float("nan")
    return float(np.mean(judgment_flip_mask(p)))


def within_row_sd(values: np.ndarray, ddof: int = 1) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    return np.std(v, axis=-1, ddof=ddof)


def pooled_within_sd(values: np.ndarray, ddof: int = 1) -> float:
    """Root mean of within-row variances (pooled repeatability SD)."""

    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] <= ddof:
        return float("nan")
    variances = np.var(v, axis=1, ddof=ddof)
    return float(np.sqrt(np.mean(variances)))


def confidence_interval_mean(values: np.ndarray, z: float = 1.96) -> tuple[float, float]:
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(v))
    if v.size == 1:
        return mean, mean
    se = float(np.std(v, ddof=1) / np.sqrt(v.size))
    return mean - z * se, mean + z * se
