"""Integration tests: data leakage, saved-result invariants, and Python/web data parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from memristor_ai.config import PROJECT_ROOT, load_config
from memristor_ai.data import assert_no_leakage, load_splits, split_indices
from memristor_ai.rng import Mulberry32, derive_seed

RESULTS = PROJECT_ROOT / "results"
WEB_DATA = PROJECT_ROOT / "web" / "public" / "data"


def _load(path: Path):
    if not path.exists():
        pytest.skip(f"Missing artifact: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_7_split_indices_are_disjoint_on_synthetic_data():
    tr, va = split_indices(60000, 50000, 10000, seed=20261215)
    assert len(tr) == 50000 and len(va) == 10000
    assert len(np.intersect1d(tr, va)) == 0
    assert tr.min() >= 0 and tr.max() < 60000
    assert va.min() >= 0 and va.max() < 60000


def test_7_mnist_splits_no_leakage_and_manifest_hashes(cfg):
    npz = PROJECT_ROOT / "data" / "processed" / "mnist_splits.npz"
    if not npz.exists():
        pytest.skip("MNIST splits not prepared; run prepare-data first.")
    splits = load_splits(cfg)
    assert len(splits.train) == 50000
    assert len(splits.validation) == 10000
    assert len(splits.test) == 10000
    assert splits.train.x_uint8.shape == (50000, 784)
    assert splits.validation.x_uint8.shape == (10000, 784)
    assert splits.test.x_uint8.shape == (10000, 784)
    assert splits.train.indices.max() < 60000 and splits.validation.indices.max() < 60000
    assert splits.test.indices.tolist() == list(range(10000))  # separate official test index domain
    assert_no_leakage(splits)
    manifest = splits.manifest
    assert manifest["train_validation_index_overlap"] == 0
    assert manifest["policy"] == cfg.data.test_policy
    assert manifest["sizes"] == {"train": 50000, "validation": 10000, "test": 10000}
    # The saved manifest in results must equal the processed manifest.
    saved = _load(RESULTS / "data_manifest.json") if (RESULTS / "data_manifest.json").exists() else None
    if saved is not None:
        assert saved["hashes"] == manifest["hashes"]


def test_gauge_selection_uses_only_validation_group_margins():
    meta = _load(RESULTS / "exp3" / "gauge_images.json")
    images = meta["images"]
    assert len(images) == 30
    assert [img["difficulty"] for img in images].count("easy") == 10
    assert [img["difficulty"] for img in images].count("normal") == 10
    assert [img["difficulty"] for img in images].count("hard") == 10
    assert len({img["validation_pos"] for img in images}) == 30
    margins = {d: [img["clean_margin"] for img in images if img["difficulty"] == d] for d in ("easy", "normal", "hard")}
    assert min(margins["easy"]) >= min(margins["normal"]) >= min(margins["hard"])
    assert min(margins["easy"]) >= max(margins["hard"])
    assert meta["split"] == "validation"


def test_saved_experiment_invariants():
    exp1 = _load(RESULTS / "exp1" / "exp1_summary.json")
    exp3 = _load(RESULTS / "exp3" / "exp3_summary.json")
    exp4 = _load(RESULTS / "exp4" / "exp4_summary.json")

    # Experiment 1: device-only noise must not create repeat flips on the same chip.
    for c in exp1["conditions"]:
        if c["mode"] == "device":
            assert c["flip_rate"] == 0.0
        if c["level_pct"] == 0:
            assert c["flip_rate"] == 0.0 and c["chip_disagreement_rate"] == 0.0

    # Experiment 3: closed-form ANOVA matches statsmodels; device-only repeat sigma is 0.
    assert exp3["statsmodels_anova_crosscheck"]["max_abs_ss_difference"] < 1e-8
    for c in exp3["conditions"].values():
        if c["mode"] == "device":
            assert c["sigma"]["repeat"] == pytest.approx(0.0, abs=1e-12)
        vals = c["variance_components"]
        assert vals["gauge"] == pytest.approx(vals["chip"] + vals["interaction"] + vals["repeat"], abs=1e-10)
        assert vals["total"] == pytest.approx(vals["image"] + vals["gauge"], abs=1e-10)

    # Experiment 4: 3-sigma threshold is exactly 3 * exp3 repeat sigma.
    for c in exp4["conditions"]:
        e3 = exp3["conditions"][c["condition_id"]]
        assert c["sigma_repeat_from_exp3"] == pytest.approx(e3["sigma"]["repeat"], abs=1e-12)
        assert c["three_sigma_threshold"] == pytest.approx(exp4["sigma_multiplier"] * c["sigma_repeat_from_exp3"], abs=1e-12)
        if c["mode"] == "device":
            assert c["three_sigma_threshold"] == pytest.approx(0.0, abs=1e-12)


def test_parity_fixtures_are_self_consistent_in_python(cfg):
    models_path = WEB_DATA / "models.json"
    fixtures_path = WEB_DATA / "parity_fixtures.json"
    images_path = WEB_DATA / "gauge_images.json"
    if not (models_path.exists() and fixtures_path.exists() and images_path.exists()):
        pytest.skip("Web data has not been exported yet; run export-web first.")
    from memristor_ai.export_web import network_from_exported_model
    from memristor_ai.memristor import create_shared_chip, infer_single_shared

    models = _load(models_path)
    fixtures = _load(fixtures_path)
    images = {int(img["image_id"]): img for img in _load(images_path)["images"]}
    nets = {key: network_from_exported_model(cfg, models, key) for key in ("baseline", "variation_aware")}
    assert len(fixtures["cases"]) >= 4
    for case in fixtures["cases"]:
        x = np.asarray(images[int(case["image_id"])]["pixels"], dtype=np.float64) / 255.0
        chip = create_shared_chip(nets[case["model"]], case["device_std_pct"] / 100.0, int(case["chip_seed"]))
        rng = Mulberry32(int(case["read_seed"]))
        for expected in case["reads"]:
            res = infer_single_shared(
                nets[case["model"]], chip, x, case["read_std_pct"] / 100.0, rng, return_logits=True
            )
            assert res["top1"] == expected["top1"]
            np.testing.assert_allclose(res["probs"], expected["probs"], atol=1e-9)
            np.testing.assert_allclose(res["logits"], expected["logits"], atol=1e-9)
            assert res["margin"] == pytest.approx(expected["margin"], abs=1e-9)


def test_report_gauge_columns_use_correct_percent_units():
    report_path = RESULTS / "SUMMARY_REPORT.md"
    if not report_path.exists():
        pytest.skip("SUMMARY_REPORT.md has not been generated yet; run report first.")
    exp3 = _load(RESULTS / "exp3" / "exp3_summary.json")
    report = report_path.read_text(encoding="utf-8")
    for cid in ("read_5", "both_5"):
        c = exp3["conditions"][cid]
        expected_row = (
            f"| {c['mode']} {c['level_pct']}% | "
            f"{c['percent_study_variation_gauge']:.1f}% | "
            f"{c['percent_contribution']['gauge']:.1f}% |"
        )
        assert expected_row in report
        assert c["percent_study_variation_gauge"] <= 100.0
        assert c["percent_contribution"]["gauge"] <= 100.0


def test_8_web_json_matches_python_summaries():
    experiments_path = WEB_DATA / "experiments.json"
    if not experiments_path.exists():
        pytest.skip("Web data has not been exported yet; run export-web first.")
    web = _load(experiments_path)
    exp1 = _load(RESULTS / "exp1" / "exp1_summary.json")
    exp2 = _load(RESULTS / "exp2" / "exp2_summary.json")
    exp3 = _load(RESULTS / "exp3" / "exp3_summary.json")
    exp4 = _load(RESULTS / "exp4" / "exp4_summary.json")

    # Exp 1 numeric identity
    assert len(web["exp1"]["conditions"]) == len(exp1["conditions"])
    for wc, pc in zip(web["exp1"]["conditions"], exp1["conditions"]):
        for key in ("accuracy_read_mean", "accuracy_majority_10", "flip_rate", "chip_disagreement_rate", "mean_margin"):
            assert wc[key] == pytest.approx(pc[key], abs=1e-12)

    # Exp 2 numeric identity
    p2 = {c["condition_id"]: c for c in exp2["conditions"]}
    for wc in web["exp2"]["conditions"]:
        pc = p2[wc["condition_id"]]
        for method, wm in wc["methods"].items():
            for key in ("accuracy", "flip_rate", "mean_reads", "chip_disagreement_rate"):
                assert wm[key] == pytest.approx(pc["methods"][method][key], abs=1e-12)

    # Exp 3 numeric identity and recommendation presence
    for wc in web["exp3"]["conditions"]:
        pc = exp3["conditions"][wc["condition_id"]]
        assert wc["variance_components"]["gauge"] == pytest.approx(pc["variance_components"]["gauge"], abs=1e-12)
        assert wc["percent_contribution"]["gauge"] == pytest.approx(pc["percent_contribution"]["gauge"], abs=1e-12)
        assert wc["sigma"]["repeat"] == pytest.approx(pc["sigma"]["repeat"], abs=1e-12)
        assert wc["judgment_metrics"]["flip_rate_within_chip"] == pytest.approx(
            pc["judgment_metrics"]["flip_rate_within_chip"], abs=1e-12
        )
        assert wc["recommendation"]["recommended_primary"] is not None

    # Exp 4 numeric identity
    p4 = {c["condition_id"]: c for c in exp4["conditions"]}
    for wc in web["exp4"]["conditions"]:
        pc = p4[wc["condition_id"]]
        assert wc["three_sigma_threshold"] == pytest.approx(pc["three_sigma_threshold"], abs=1e-12)
        for method, wm in wc["methods"].items():
            for key in ("accuracy", "flip_rate", "mean_reads", "accuracy_per_read"):
                if wm[key] is None:
                    assert pc["methods"][method][key] is None
                else:
                    assert wm[key] == pytest.approx(pc["methods"][method][key], abs=1e-12)
