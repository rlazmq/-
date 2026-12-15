"""Agreement coefficients: Fleiss' kappa and Cohen's kappa.

Fleiss' kappa is used when multiple raters (reads or chips) classify the same
set of items. Cohen's kappa is used for exactly two raters (e.g. one chip's
majority label vs the true digit). Undefined cases are returned as ``None`` with
a reason instead of silently producing NaN.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

N_CATEGORIES = 10
_EPS = 1e-12


def _interpretation(kappa: float | None) -> tuple[str, str]:
    if kappa is None:
        return "undefined", "정의되지 않음"
    if kappa < 0.0:
        return "poor", "일치도가 우연보다 낮음"
    if kappa < 0.20:
        return "slight", "매우 약한 일치"
    if kappa < 0.40:
        return "fair", "약한 일치"
    if kappa < 0.60:
        return "moderate", "보통 일치"
    if kappa < 0.80:
        return "substantial", "상당한 일치"
    return "almost_perfect", "거의 완전한 일치"


def fleiss_kappa(ratings: np.ndarray, n_categories: int = N_CATEGORIES) -> dict[str, Any]:
    """Fleiss' kappa for a matrix of shape (n_items, n_raters)."""

    r = np.asarray(ratings, dtype=np.int64)
    if r.ndim != 2:
        raise ValueError("ratings must be 2-D (items x raters)")
    n_items, n_raters = r.shape
    if n_items < 1 or n_raters < 2:
        return {
            "kappa": None,
            "p_bar": None,
            "p_e": None,
            "n_items": int(n_items),
            "n_raters": int(n_raters),
            "n_categories": int(n_categories),
            "reason": "need_at_least_two_raters_and_one_item",
            "interpretation": "undefined",
            "interpretation_ko": "정의되지 않음",
        }
    if r.min() < 0 or r.max() >= n_categories:
        raise ValueError("ratings contain a category outside 0..n_categories-1")
    counts = np.zeros((n_items, n_categories), dtype=np.float64)
    for cat in range(n_categories):
        counts[:, cat] = np.sum(r == cat, axis=1)
    p_i = (np.sum(counts * counts, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    totals = np.sum(counts, axis=0)
    p_j = totals / (n_items * n_raters)
    p_e = float(np.sum(p_j * p_j))
    if 1.0 - p_e <= _EPS:
        return {
            "kappa": None,
            "p_bar": p_bar,
            "p_e": p_e,
            "n_items": int(n_items),
            "n_raters": int(n_raters),
            "n_categories": int(n_categories),
            "reason": "expected_agreement_equals_one",
            "interpretation": "undefined",
            "interpretation_ko": "정의되지 않음",
        }
    kappa = (p_bar - p_e) / (1.0 - p_e)
    label_en, label_ko = _interpretation(kappa)
    return {
        "kappa": float(kappa),
        "p_bar": p_bar,
        "p_e": p_e,
        "n_items": int(n_items),
        "n_raters": int(n_raters),
        "n_categories": int(n_categories),
        "reason": None,
        "interpretation": label_en,
        "interpretation_ko": label_ko,
    }


def cohen_kappa(a: np.ndarray, b: np.ndarray, n_categories: int = N_CATEGORIES) -> dict[str, Any]:
    """Cohen's kappa for two raters over the same items."""

    x = np.asarray(a, dtype=np.int64).ravel()
    y = np.asarray(b, dtype=np.int64).ravel()
    if x.shape != y.shape:
        raise ValueError("a and b must have the same length")
    n = int(x.size)
    if n == 0:
        return {
            "kappa": None,
            "p_o": None,
            "p_e": None,
            "n_items": 0,
            "reason": "empty_input",
            "interpretation": "undefined",
            "interpretation_ko": "정의되지 않음",
        }
    p_o = float(np.mean(x == y))
    cx = np.bincount(x, minlength=n_categories).astype(np.float64) / n
    cy = np.bincount(y, minlength=n_categories).astype(np.float64) / n
    p_e = float(np.dot(cx, cy))
    if 1.0 - p_e <= _EPS:
        return {
            "kappa": None,
            "p_o": p_o,
            "p_e": p_e,
            "n_items": n,
            "reason": "expected_agreement_equals_one",
            "interpretation": "undefined",
            "interpretation_ko": "정의되지 않음",
        }
    kappa = (p_o - p_e) / (1.0 - p_e)
    label_en, label_ko = _interpretation(kappa)
    return {
        "kappa": float(kappa),
        "p_o": p_o,
        "p_e": p_e,
        "n_items": n,
        "reason": None,
        "interpretation": label_en,
        "interpretation_ko": label_ko,
    }


def mean_pairwise_cohen(raters_by_item: np.ndarray) -> dict[str, Any]:
    """Mean pairwise Cohen's kappa for an (n_raters, n_items) array."""

    r = np.asarray(raters_by_item, dtype=np.int64)
    if r.ndim != 2:
        raise ValueError("raters_by_item must be 2-D (raters x items)")
    n_raters = int(r.shape[0])
    values: list[float] = []
    details: list[dict[str, Any]] = []
    for i, j in combinations(range(n_raters), 2):
        res = cohen_kappa(r[i], r[j])
        details.append({"pair": [int(i), int(j)], "kappa": res["kappa"], "p_o": res["p_o"]})
        if res["kappa"] is not None:
            values.append(float(res["kappa"]))
    mean_kappa = float(np.mean(values)) if values else None
    label_en, label_ko = _interpretation(mean_kappa)
    pairwise_mean_agreement = (
        float(np.mean([d["p_o"] for d in details if d["p_o"] is not None])) if details else None
    )
    return {
        "kappa": mean_kappa,
        "n_pairs": len(details),
        "n_defined_pairs": len(values),
        "min_kappa": float(np.min(values)) if values else None,
        "max_kappa": float(np.max(values)) if values else None,
        "mean_raw_agreement": pairwise_mean_agreement,
        "interpretation": label_en,
        "interpretation_ko": label_ko,
        "pairs": details,
    }


KAPPA_LIMITATIONS = [
    "카파 계수는 우연에 의한 일치를 보정하지만, 범주 유행(prevalence)과 평가자 편향의 영향을 받는다.",
    "매우 불균형한 범주 분포에서는 높은 원시 일치율(raw agreement)과 낮은 카파가 동시에 나타날 수 있다(카파 역설).",
    "숫자 0~9는 순서가 있지만 카파는 순서를 고려하지 않고 서로 다른 범주로 취급한다. 1과 7의 혼동과 1과 9의 혼동을 같은 오류로 본다.",
    "30장의 작은 표본에서 추정하므로 신뢰구간이 넓고, 어려운 이미지가 많이 포함되면 값이 낮아진다.",
    "Fleiss' kappa는 평가자 수가 고정되고 각 항목을 독립적으로 평가한다고 가정한다. 같은 칩의 반복 읽기는 독립이 아닐 수 있으므로 보조 지표로 해석한다.",
]
