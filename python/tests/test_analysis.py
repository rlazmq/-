"""Tests for voting rules, stopping rules, kappa, Gauge R&R and recommendation logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from memristor_ai.common import simulate_stopping_rule
from memristor_ai.gauge import analyze_gauge, anova_from_tidy, statsmodels_anova_crosscheck
from memristor_ai.kappa import cohen_kappa, fleiss_kappa, mean_pairwise_cohen
from memristor_ai.metrics import judgment_flip_mask, voting_decision
from memristor_ai.recommend import recommend_for_condition


def test_voting_tie_break_and_flip_mask():
    counts = np.array([[1, 1, 0], [0, 1, 1], [2, 2, 0]])
    sums = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 2.0], [3.0, 2.9, 0.0]])
    assert voting_decision(counts, sums).tolist() == [0, 2, 0]
    assert voting_decision(np.array([[1, 1, 0]])).tolist() == [0]  # lowest digit on count+score tie
    preds = np.array([[1, 1, 1], [1, 2, 1], [3, 3, 3]])
    assert judgment_flip_mask(preds).tolist() == [False, True, False]


def test_stopping_rule_threshold_counts_and_majority():
    # 3 images, 3 reads. Image 0 stops at read 1; image 1 stops at read 2; image 2 uses all 3.
    probs = np.zeros((3, 3, 10))
    probs[:, :, :] = 0.0
    # Image 0: digit 1 dominant with margin 0.8 > 0.5 at first read.
    for k in range(3):
        probs[k, 0, 1] = 0.9
        probs[k, 0, 2] = 0.1
    # Image 1: first read margin 0.4 (continues); then averaged margin > 0.5 after second read.
    probs[0, 1, 3] = 0.7
    probs[0, 1, 4] = 0.3
    probs[1, 1, 3] = 0.9
    probs[1, 1, 4] = 0.1
    probs[2, 1, 3] = 0.5
    probs[2, 1, 4] = 0.5
    # Image 2: always ambiguous (two reads for 5, one for 6), majority should be 5 at max 3.
    probs[0, 2, 5] = 0.55
    probs[0, 2, 6] = 0.45
    probs[1, 2, 6] = 0.55
    probs[1, 2, 5] = 0.45
    probs[2, 2, 5] = 0.55
    probs[2, 2, 6] = 0.45
    labels, used = simulate_stopping_rule(probs, threshold=0.5, max_reads=3)
    assert labels.tolist() == [1, 3, 5]
    assert used.tolist() == [1, 2, 3]
    labels_max2, used_max2 = simulate_stopping_rule(probs, threshold=0.5, max_reads=2)
    assert used_max2.tolist() == [1, 2, 2]
    assert labels_max2.tolist() == [1, 3, 5]  # tie 1-1 broken by summed probabilities


def test_kappa_perfect_chance_and_undefined():
    perfect = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]])
    res = fleiss_kappa(perfect)
    assert res["kappa"] == pytest.approx(1.0)
    assert res["n_items"] == 3 and res["n_raters"] == 4

    chance = np.array([[0, 1], [1, 0]])
    res2 = fleiss_kappa(chance)
    assert res2["kappa"] == pytest.approx(-1.0)

    undefined = fleiss_kappa(np.array([[3, 3], [3, 3]]))
    assert undefined["kappa"] is None and undefined["reason"] == "expected_agreement_equals_one"

    one_rater = fleiss_kappa(np.array([[1], [2]]))
    assert one_rater["kappa"] is None


def test_cohen_kappa_matches_sklearn_and_handles_constant():
    rng = np.random.default_rng(7)
    a = rng.integers(0, 10, size=200)
    b = np.where(rng.random(200) < 0.6, a, rng.integers(0, 10, size=200))
    ours = cohen_kappa(a, b)
    ref = cohen_kappa_score(a, b, labels=list(range(10)))
    assert ours["kappa"] == pytest.approx(float(ref), abs=1e-12)
    same = cohen_kappa(np.array([2, 2, 2]), np.array([2, 2, 2]))
    assert same["kappa"] is None and same["reason"] == "expected_agreement_equals_one"

    raters = np.stack([a, b, np.where(rng.random(200) < 0.5, a, b)])
    pair = mean_pairwise_cohen(raters)
    assert pair["n_pairs"] == 3 and pair["n_defined_pairs"] <= 3
    assert pair["kappa"] is not None


def _synthetic_gauge_df(seed: int = 123, n_images: int = 20, n_chips: int = 5, n_repeats: int = 3, noise: float = 0.03) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_margin = {"easy": 0.70, "normal": 0.45, "hard": 0.20}
    difficulties = ["easy", "normal", "hard"]
    rows = []
    for i in range(n_images):
        difficulty = difficulties[i % 3]
        true = int(i % 10)
        image_effect = rng.normal(0.0, 0.02)
        for c in range(n_chips):
            chip_effect = rng.normal(0.0, 0.015)
            interaction = rng.normal(0.0, 0.02)
            for r in range(n_repeats):
                margin = float(np.clip(base_margin[difficulty] + image_effect + chip_effect + interaction + rng.normal(0.0, noise), 0.001, 0.999))
                pred = true if margin > 0.30 else int((true + 1) % 10)
                rows.append(
                    {
                        "image_id": i,
                        "difficulty": difficulty,
                        "true_label": true,
                        "chip_id": c,
                        "repeat": r,
                        "pred": pred,
                        "margin": margin,
                        "correct": int(pred == true),
                    }
                )
    return pd.DataFrame(rows)


def test_gauge_anova_shares_and_statsmodels_crosscheck():
    df = _synthetic_gauge_df(noise=0.03)
    res = anova_from_tidy(df)
    vc = res["variance_components"]
    assert vc["image"] > 0 and vc["repeat"] > 0
    assert vc["gauge"] == pytest.approx(vc["chip"] + vc["interaction"] + vc["repeat"])
    assert vc["total"] == pytest.approx(vc["image"] + vc["gauge"])
    assert res["percent_contribution"]["gauge"] == pytest.approx(
        100.0 * vc["gauge"] / vc["total"], abs=1e-10
    )
    assert sum(res["percent_contribution"][k] for k in ("image", "chip", "interaction", "repeat")) == pytest.approx(100.0)
    assert sum(res["shares_of_gauge"][k] for k in ("repeat", "chip", "interaction")) == pytest.approx(1.0)
    assert all(v >= 0.0 for v in res["sigma2"].values())
    assert res["sigma"]["repeat"] == pytest.approx(np.sqrt(vc["repeat"]), rel=1e-12)
    sm = statsmodels_anova_crosscheck(df)
    closed = sm["closed_form_ss"]
    sm_ss = sm["statsmodels_ss"]
    assert closed["image"] == pytest.approx(sm_ss["C(image_id)"], abs=1e-8)
    assert closed["chip"] == pytest.approx(sm_ss["C(chip_id)"], abs=1e-8)
    assert closed["interaction"] == pytest.approx(sm_ss["C(image_id):C(chip_id)"], abs=1e-8)
    assert closed["residual"] == pytest.approx(sm_ss["Residual"], abs=1e-8)

    full = analyze_gauge(df)
    assert 0.0 <= full["judgment_metrics"]["flip_rate_within_chip"] <= 1.0
    assert full["kappa"]["within_chip"]["mean_fleiss_kappa"] is not None
    assert full["kappa"]["against_truth"]["pooled_majority_accuracy"] is not None
    # Negative raw variance estimates are retained and truncated in the reported components.
    assert all(v >= 0.0 for v in full["variance_components"].values())


def _fake_gauge(repeat_share: float, chip_related_share: float, flip: float = 0.0, chip_dis: float = 0.0, gauge_pct: float = 40.0, gauge_var: float = 0.01):
    return {
        "variance_components": {"gauge": gauge_var, "total": gauge_var / (gauge_pct / 100.0) if gauge_pct > 0 else 1.0},
        "percent_contribution": {"gauge": gauge_pct},
        "shares_of_gauge": {
            "repeat": repeat_share,
            "chip_related": chip_related_share,
            "chip": chip_related_share * 0.8,
            "interaction": chip_related_share * 0.2,
        },
        "judgment_metrics": {
            "flip_rate_within_chip": flip,
            "chip_disagreement_rate_chip_majority": chip_dis,
        },
    }


def test_recommendation_component_triage(cfg):
    stable = recommend_for_condition(cfg, "both", 0, _fake_gauge(0, 0, gauge_pct=0.0, gauge_var=0.0), None)
    assert stable["diagnosis"] == "stable" and stable["recommended_primary"] == "none"

    read_dom = recommend_for_condition(cfg, "read", 5, _fake_gauge(0.85, 0.15, flip=0.3), None)
    assert read_dom["diagnosis"] == "read_dominant"
    assert read_dom["recommended_primary"] == "adaptive"
    assert "adaptive" in read_dom["candidate_methods"]

    chip_dom = recommend_for_condition(cfg, "device", 5, _fake_gauge(0.0, 1.0, chip_dis=0.2), None)
    assert chip_dom["diagnosis"] == "chip_dominant"
    assert chip_dom["recommended_primary"] == "variation_aware"

    mixed = recommend_for_condition(cfg, "both", 5, _fake_gauge(0.45, 0.55, flip=0.2, chip_dis=0.1), None)
    assert mixed["diagnosis"] == "mixed"
    assert mixed["recommended_primary"] == "variation_aware_fixed_3"

    # Low %GRR alone must not hide observed judgment flips.
    misleading = recommend_for_condition(cfg, "read", 1, _fake_gauge(0.9, 0.1, flip=0.25, gauge_pct=1.5), None)
    assert misleading["diagnosis"] == "read_dominant"
    assert "판정 불안정" in misleading["rationale_ko"]
