"""Export Python research artifacts into JSON files consumed by the React dashboard."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    condition_id,
    load_baseline_network,
    load_robust_network,
    read_json,
    to_json_safe,
    write_json,
)
from .config import Config, cfg_to_plain, ensure_dir, deviation_std, project_path
from .data import get_split
from .memristor import (
    ChipReadModel,
    MemristorNetwork,
    clean_forward,
    create_chip,
    create_shared_chip,
    infer_single_shared,
)
from .metrics import accuracy, top2_from_probs, voting_decision
from .model import load_model_weights, plain_float_probs
from .recommend import recommend_for_condition
from .rng import Mulberry32, derive_seed, spawn_rng

WEB_FILES = [
    "manifest.json",
    "models.json",
    "gauge_images.json",
    "experiments.json",
    "chip_lab.json",
    "parity_fixtures.json",
]


def _compact_write(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(to_json_safe(payload), fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _model_layers(weights: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    for name in ("fc1", "fc2"):
        w = np.round(np.asarray(weights[f"{name}_weight"], dtype=np.float64), 8)
        b = np.round(np.asarray(weights[f"{name}_bias"], dtype=np.float64), 8)
        layers.append(
            {
                "name": name,
                "in_dim": int(w.shape[1]),
                "out_dim": int(w.shape[0]),
                "w_ref": float(np.max(np.abs(w))),
                "bias": b.reshape(-1).tolist(),
                "weights": w.reshape(-1).tolist(),
            }
        )
    return layers


def network_from_exported_model(cfg: Config, models_payload: dict[str, Any], key: str) -> MemristorNetwork:
    layers = models_payload["models"][key]["layers"]
    weights: dict[str, np.ndarray] = {}
    for layer in layers:
        weights[f"{layer['name']}_weight"] = np.asarray(layer["weights"], dtype=np.float64).reshape(
            int(layer["out_dim"]), int(layer["in_dim"])
        )
        weights[f"{layer['name']}_bias"] = np.asarray(layer["bias"], dtype=np.float64)
    network = MemristorNetwork.from_config(weights, cfg)
    for i, layer in enumerate(network.layers):
        if abs(layer.w_ref - float(layers[i]["w_ref"])) > 1e-12:
            raise AssertionError(f"Exported w_ref mismatch for layer {layer.name}")
    return network


def _select_exp1(summary: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "condition_id",
        "mode",
        "level_pct",
        "read_sd_pct",
        "device_sd_pct",
        "accuracy_read_mean",
        "accuracy_first_read",
        "accuracy_majority_10",
        "flip_rate",
        "mean_margin",
        "repeat_margin_sd_pooled",
        "chip_accuracy_mean",
        "chip_majority_accuracy",
        "chip_disagreement_rate",
        "device_clipped_cells_primary",
        "device_clipped_pct_primary",
        "read_expected_clipped_cells_per_read_primary",
        "read_expected_clipped_pct_per_read_primary",
    ]
    return {
        "title": summary["title"],
        "description": summary["description"],
        "split_used": summary["split_used"],
        "definitions": summary["definitions"],
        "conditions": [{k: c.get(k) for k in keys} for c in summary["conditions"]],
        "caveat": summary["caveat"],
    }


def _select_exp2(summary: dict[str, Any]) -> dict[str, Any]:
    method_keys = [
        "accuracy",
        "flip_rate",
        "mean_reads",
        "accuracy_per_read",
        "chip_disagreement_rate",
        "chip_representative_accuracy",
        "chip_majority_accuracy",
    ]
    conditions = []
    for c in summary["conditions"]:
        conditions.append(
            {
                "condition_id": c["condition_id"],
                "mode": c["mode"],
                "level_pct": c["level_pct"],
                "adaptive_threshold": c["adaptive_threshold"],
                "methods": {m: {k: v.get(k) for k in method_keys} for m, v in c["methods"].items()},
            }
        )
    return {
        "title": summary["title"],
        "description": summary["description"],
        "split_used": summary["split_used"],
        "chips": summary["chips"],
        "decision_trials": summary["decision_trials"],
        "max_reads": summary["max_reads"],
        "methods": summary["methods"],
        "definitions": summary["definitions"],
        "conditions": conditions,
        "caveat": summary["caveat"],
    }


def _compact_exp3_condition(entry: dict[str, Any], recommendation: dict[str, Any]) -> dict[str, Any]:
    kappa = entry["kappa"]
    between = kappa["between_chip"]
    return {
        "condition_id": entry["condition_id"] if "condition_id" in entry else condition_id(entry["mode"], entry["level_pct"]),
        "mode": entry["mode"],
        "level_pct": entry["level_pct"],
        "read_sd_pct": entry["read_sd_pct"],
        "device_sd_pct": entry["device_sd_pct"],
        "design": entry["design"],
        "grand_mean_margin": entry["grand_mean_margin"],
        "variance_components": entry["variance_components"],
        "sigma": entry["sigma"],
        "percent_contribution": entry["percent_contribution"],
        "percent_study_variation_gauge": entry["percent_study_variation_gauge"],
        "shares_of_gauge": entry["shares_of_gauge"],
        "distinct_categories_ndc": entry["distinct_categories_ndc"],
        "capability_index_snr": entry["capability_index_snr"],
        "negative_raw_estimates": entry["negative_raw_estimates"],
        "judgment_metrics": entry["judgment_metrics"],
        "kappa": {
            "within_chip": {
                "mean_fleiss_kappa": kappa["within_chip"]["mean_fleiss_kappa"],
                "min_chip_kappa": kappa["within_chip"]["min_chip_kappa"],
                "max_chip_kappa": kappa["within_chip"]["max_chip_kappa"],
                "n_chips_defined": kappa["within_chip"]["n_chips_defined"],
                "interpretation": kappa["within_chip"]["interpretation"],
                "interpretation_ko": kappa["within_chip"]["interpretation_ko"],
            },
            "between_chip": {
                "fleiss_kappa": between["fleiss_kappa"],
                "pairwise_cohen": {
                    "kappa": between["pairwise_cohen"]["kappa"],
                    "min_kappa": between["pairwise_cohen"]["min_kappa"],
                    "max_kappa": between["pairwise_cohen"]["max_kappa"],
                    "mean_raw_agreement": between["pairwise_cohen"]["mean_raw_agreement"],
                    "n_pairs": between["pairwise_cohen"]["n_pairs"],
                    "n_defined_pairs": between["pairwise_cohen"]["n_defined_pairs"],
                    "interpretation": between["pairwise_cohen"]["interpretation"],
                    "interpretation_ko": between["pairwise_cohen"]["interpretation_ko"],
                },
            },
            "against_truth": {
                "mean_cohen_kappa": kappa["against_truth"]["mean_cohen_kappa"],
                "min_chip_kappa": kappa["against_truth"]["min_chip_kappa"],
                "max_chip_kappa": kappa["against_truth"]["max_chip_kappa"],
                "n_chips_defined": kappa["against_truth"]["n_chips_defined"],
                "pooled_majority_accuracy": kappa["against_truth"]["pooled_majority_accuracy"],
                "first_read_accuracy": kappa["against_truth"]["first_read_accuracy"],
            },
        },
        "difficulty_breakdown": entry["difficulty_breakdown"],
        "clipping": entry["clipping"],
        "recommendation": recommendation,
    }


def _select_exp4(summary: dict[str, Any]) -> dict[str, Any]:
    conditions = []
    for c in summary["conditions"]:
        conditions.append(
            {
                "condition_id": c["condition_id"],
                "mode": c["mode"],
                "level_pct": c["level_pct"],
                "sigma_repeat_from_exp3": c["sigma_repeat_from_exp3"],
                "sigma_multiplier": c["sigma_multiplier"],
                "three_sigma_threshold": c["three_sigma_threshold"],
                "validation_tuned_threshold": c["validation_tuned_threshold"],
                "methods": c["methods"],
            }
        )
    return {
        "title": summary["title"],
        "description": summary["description"],
        "split_used": summary["split_used"],
        "sigma_source": summary["sigma_source"],
        "max_reads": summary["max_reads"],
        "decision_trials": summary["decision_trials"],
        "stopping_rule": summary["stopping_rule"],
        "definitions": summary["definitions"],
        "limitations": summary["limitations"],
        "conditions": conditions,
        "caveat": summary["caveat"],
    }


def _build_chip_lab(
    cfg: Config, net: MemristorNetwork, gauge_images: list[dict[str, Any]]
) -> dict[str, Any]:
    master = int(cfg.seed)
    x_imgs = np.array([img["pixels"] for img in gauge_images], dtype=np.float64) / 255.0
    n_images = len(gauge_images)
    repeats = 5
    n_chips = 6
    chip_names = ["Chip A", "Chip B", "Chip C", "Chip D", "Chip E", "Chip F"]
    scenarios: list[dict[str, Any]] = []

    for mode in cfg.exp3.modes:
        for level in cfg.exp3.levels_pct:
            read_std, device_std = deviation_std(level, mode)
            cid = condition_id(mode, level)
            pred_flat: list[int] = []
            margin_flat: list[float] = []
            top1_flat: list[float] = []
            chip_majority_flat: list[int] = []
            chip_stats: list[dict[str, Any]] = []
            for c in range(n_chips):
                chip = create_chip(
                    net,
                    device_std,
                    rng=spawn_rng(master, "chiplab", mode, level, "chip", c),
                    label=f"chiplab-{cid}-{chip_names[c]}",
                )
                rm = ChipReadModel(net, chip, x_imgs, read_std)
                read_rng = spawn_rng(master, "chiplab", mode, level, "reads", c)
                probs = np.empty((repeats, n_images, 10), dtype=np.float64)
                for r in range(repeats):
                    probs[r] = rm.read_probs(read_rng)
                top = top2_from_probs(probs)
                preds = top["top1"]  # (repeats, images)
                counts = np.zeros((n_images, 10), dtype=np.int64)
                for r in range(repeats):
                    counts[np.arange(n_images), preds[r]] += 1
                majority = voting_decision(counts)
                for i in range(n_images):
                    chip_majority_flat.append(int(majority[i]))
                    for r in range(repeats):
                        pred_flat.append(int(preds[r, i]))
                        margin_flat.append(round(float(top["margin"][r, i]), 6))
                        top1_flat.append(round(float(top["s1"][r, i]), 6))
                stats = chip.stats()
                chip_stats.append(
                    {
                        "chip_id": c,
                        "label": chip_names[c],
                        "device_std_pct": stats["device_std_pct"],
                        "realized_offset_mean_pct": stats["realized_offset_mean_pct"],
                        "realized_offset_sd_pct": stats["realized_offset_sd_pct"],
                        "realized_abs_offset_mean_pct": stats["realized_abs_offset_mean_pct"],
                        "device_clipped_cells": int(chip.clipped_cells),
                        "total_cells": int(chip.total_cells),
                        "device_clipped_pct": stats["device_clipped_pct"],
                        "expected_read_clipped_cells_per_read": round(float(rm.expected_read_clipped_cells), 3),
                    }
                )
            majority_matrix = np.array(chip_majority_flat, dtype=np.int64).reshape(n_chips, n_images)
            unanimous = np.all(majority_matrix == majority_matrix[:1, :], axis=0)
            scenarios.append(
                {
                    "condition_id": cid,
                    "mode": mode,
                    "level_pct": level,
                    "read_sd_pct": round(read_std * 100, 3),
                    "device_sd_pct": round(device_std * 100, 3),
                    "shape": [n_chips, n_images, repeats],
                    "chip_majority_shape": [n_chips, n_images],
                    "pred": pred_flat,
                    "margin": margin_flat,
                    "top1_prob": top1_flat,
                    "chip_majority": chip_majority_flat,
                    "chip_unanimity_rate": float(np.mean(unanimous)),
                    "chip_disagreement_rate": float(1.0 - np.mean(unanimous)),
                    "chips": chip_stats,
                }
            )
    return {
        "description": "같은 검증 이미지 30장을 6개 가상 칩에 넣고 칩마다 5회 읽은 Python 결과. pred/margin/top1_prob의 순서는 [chip][image][repeat]이며 인덱스는 (chip*30 + image)*5 + repeat이다.",
        "index_order": "[chip][image][repeat]",
        "n_chips": n_chips,
        "n_images": n_images,
        "repeats": repeats,
        "chip_names": chip_names,
        "scenarios": scenarios,
    }


def _build_parity_fixtures(
    cfg: Config,
    models_payload: dict[str, Any],
    web_images: dict[str, Any],
) -> dict[str, Any]:
    master = int(cfg.seed)
    nets = {
        "baseline": network_from_exported_model(cfg, models_payload, "baseline"),
        "variation_aware": network_from_exported_model(cfg, models_payload, "variation_aware"),
    }
    images = {int(img["image_id"]): img for img in web_images["images"]}
    case_specs = [
        ("clean_baseline", "baseline", 0, 0.0, 0.0),
        ("read_only_5_baseline", "baseline", 5, 0.0, 5.0),
        ("device_only_5_baseline", "baseline", 12, 5.0, 0.0),
        ("both_5_baseline", "baseline", 20, 5.0, 5.0),
        ("both_10_variation_aware", "variation_aware", 25, 10.0, 10.0),
        ("both_20_variation_aware", "variation_aware", 29, 20.0, 20.0),
    ]
    n_reads = 3
    cases: list[dict[str, Any]] = []
    for spec_id, model_key, image_id, dev_pct, read_pct in case_specs:
        x = np.array(images[image_id]["pixels"], dtype=np.float64) / 255.0
        chip_seed = derive_seed(master, "parity", spec_id, "chip")
        read_seed = derive_seed(master, "parity", spec_id, "reads")
        net = nets[model_key]
        chip = create_shared_chip(net, dev_pct / 100.0, chip_seed)
        rng = Mulberry32(read_seed)
        reads: list[dict[str, Any]] = []
        for _ in range(n_reads):
            res = infer_single_shared(net, chip, x, read_pct / 100.0, rng, return_logits=True)
            reads.append(
                {
                    "top1": int(res["top1"]),
                    "top2": int(res["top2"]),
                    "s1": round(float(res["s1"]), 12),
                    "s2": round(float(res["s2"]), 12),
                    "margin": round(float(res["margin"]), 12),
                    "probs": [round(float(v), 12) for v in np.asarray(res["probs"]).tolist()],
                    "logits": [round(float(v), 12) for v in np.asarray(res["logits"]).tolist()],
                }
            )
        cases.append(
            {
                "id": spec_id,
                "model": model_key,
                "image_id": image_id,
                "device_std_pct": dev_pct,
                "read_std_pct": read_pct,
                "chip_seed": chip_seed,
                "read_seed": read_seed,
                "n_reads": n_reads,
                "chip_device_clipped_cells": int(chip.clipped_cells),
                "reads": reads,
            }
        )
    return {
        "description": "같은 내보낸 모델 가중치, 같은 이미지, 같은 시드에서 Python과 웹 TypeScript의 추론 결과를 비교하기 위한 고정 입력. 읽기 1회마다 Mulberry32 스트림에서 새 난수를 소비한다.",
        "tolerance": {"probability_abs": 1e-4, "logit_abs": 1e-3, "margin_abs": 2e-4},
        "normal_cdf_note": "Python은 scipy.special.ndtr, 웹은 동일 용도의 고정밀 근사를 사용하므로 확률은 허용 오차 내에서 일치한다.",
        "cases": cases,
    }


def export_web(cfg: Config) -> dict[str, Any]:
    """Read all experiment results and write web/src/data/*.json."""

    results_dir = project_path(cfg, "results_dir")
    exp1 = read_json(results_dir / "exp1" / "exp1_summary.json")
    exp2 = read_json(results_dir / "exp2" / "exp2_summary.json")
    exp3 = read_json(results_dir / "exp3" / "exp3_summary.json")
    exp4 = read_json(results_dir / "exp4" / "exp4_summary.json")
    blind = read_json(results_dir / "blind" / "blind_summary.json")
    blind_analysis = read_json(results_dir / "blind" / "blind_analysis_only.json")
    blind_answer = read_json(results_dir / "blind" / "blind_answer_key.json")
    tuning = read_json(results_dir / "tuning" / "threshold_tuning.json")
    gauge_src = read_json(results_dir / "exp3" / "gauge_images.json")
    data_manifest = read_json(results_dir / "data_manifest.json")
    training_summary = read_json(project_path(cfg, "artifacts_dir") / "training_summary.json")

    web_dir = ensure_dir(project_path(cfg, "web_data_dir"))
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ---------- Models (rounded weights used by both TS and parity fixtures) ----------
    plain_weights = load_model_weights(cfg, "plain")
    aware_weights = load_model_weights(cfg, "variation_aware")
    spec_payload = {
        "g_min_ms": float(cfg.memristor.g_min_ms),
        "g_max_ms": float(cfg.memristor.g_max_ms),
        "levels": int(cfg.memristor.quantization_levels),
        "span_ms": float(cfg.memristor.g_max_ms - cfg.memristor.g_min_ms),
        "step_ms": float((cfg.memristor.g_max_ms - cfg.memristor.g_min_ms) / (int(cfg.memristor.quantization_levels) - 1)),
        "deviation_levels_pct": list(cfg.memristor.deviation_levels_pct),
        "read_voltage_example_v": float(cfg.memristor.read_voltage_v),
        "deviation_definition": cfg.memristor.deviation_definition,
    }
    models_payload = {
        "spec": spec_payload,
        "models": {
            "baseline": {
                "label": "일반 학습 멤리스터 모델",
                "description": "일반 float 학습 후 64단계 차동 멤리스터 전도도로 사상한 기준 모델",
                "layers": _model_layers(plain_weights),
            },
            "variation_aware": {
                "label": "편차 고려 학습 멤리스터 모델",
                "description": "학습 중 읽기 5%·소자 간 5% 편차와 64단계 양자화를 경험한 모델",
                "layers": _model_layers(aware_weights),
            },
        },
    }
    _compact_write(web_dir / "models.json", models_payload)

    # ---------- 30 gauge images ----------
    web_images = {
        "split": "validation",
        "selection": {k: v for k, v in gauge_src.items() if k != "images"},
        "images": [
            {
                "image_id": int(img["image_id"]),
                "difficulty": img["difficulty"],
                "true_label": int(img["true_label"]),
                "clean_margin": float(img["clean_margin"]),
                "clean_top1": int(img["clean_top1"]),
                "clean_top2": int(img["clean_top2"]),
                "validation_pos": int(img["validation_pos"]),
                "pixels": img["pixels"],
            }
            for img in gauge_src["images"]
        ],
    }
    _compact_write(web_dir / "gauge_images.json", web_images)

    # ---------- Recommendations for all exp3 conditions ----------
    exp2_by_cid = {c["condition_id"]: c for c in exp2["conditions"]}
    recommendations: dict[str, Any] = {}
    exp3_conditions_web: list[dict[str, Any]] = []
    for cid, entry in exp3["conditions"].items():
        rec = recommend_for_condition(cfg, entry["mode"], entry["level_pct"], entry, exp2_by_cid.get(cid))
        recommendations[cid] = rec
        exp3_conditions_web.append(_compact_exp3_condition(entry, rec))
    write_json(results_dir / "recommendations.json", {"conditions": recommendations})

    # ---------- Experiments payload ----------
    blind_cases_web: list[dict[str, Any]] = []
    for analysis_case, answer_case, pred_case in zip(blind_analysis["cases"], blind_answer["cases"], blind["cases"]):
        blind_cases_web.append(
            {
                "case_id": analysis_case["case_id"],
                "design": analysis_case["design"],
                "diagnostic_features": analysis_case["diagnostic_features"],
                "diagnostics": analysis_case["diagnostics"],
                "true_mode": answer_case["mode"],
                "true_level_pct": answer_case["level_pct"],
                "true_condition_id": answer_case["condition_id"],
                "true_relative_size": (
                    "low" if float(answer_case["level_pct"]) <= 2 else "medium" if float(answer_case["level_pct"]) <= 10 else "high"
                ),
                "auto_predicted_mode": pred_case["predicted_mode"],
                "auto_predicted_level_pct": pred_case["predicted_level_pct"],
                "auto_predicted_relative_size": pred_case["predicted_relative_size"],
                "auto_mode_correct": pred_case["mode_correct"],
                "auto_level_correct": pred_case["level_correct"],
                "auto_relative_size_correct": pred_case["relative_size_correct"],
            }
        )

    experiments_payload = {
        "generated_at": generated_at,
        "threshold_tuning": {
            "split_used": tuning["split_used"],
            "validation_image_limit": tuning["validation_image_limit"],
            "selection_rule": tuning["selection_rule"],
            "conditions": [
                {
                    "condition_id": cid,
                    "mode": c["mode"],
                    "level_pct": c["level_pct"],
                    "selected_threshold": c["selected_threshold"],
                    "validation_accuracy": c["validation_accuracy"],
                    "validation_mean_reads": c["validation_mean_reads"],
                    "validation_image_count": c["validation_image_count"],
                }
                for cid, c in tuning["conditions"].items()
            ],
        },
        "exp1": _select_exp1(exp1),
        "exp2": _select_exp2(exp2),
        "exp3": {
            "title": exp3["title"],
            "description": exp3["description"],
            "split_used": exp3["split_used"],
            "design": exp3["design"],
            "selection": exp3["selection"],
            "default_condition": exp3["default_condition"],
            "methods": exp3["methods"],
            "kappa_limitations": exp3["kappa_limitations"],
            "conditions": exp3_conditions_web,
            "caveat": exp3["caveat"],
        },
        "exp4": _select_exp4(exp4),
        "blind": {
            "n_cases": blind["n_cases"],
            "accuracy_mode": blind["accuracy_mode"],
            "accuracy_level_exact": blind["accuracy_level_exact"],
            "accuracy_relative_size": blind["accuracy_relative_size"],
            "accuracy_condition_exact": blind["accuracy_condition_exact"],
            "relative_size_bins": blind["relative_size_bins"],
            "automated_classifier": blind["automated_classifier"],
            "human_blind_test": blind["human_blind_test"],
            "limitations": blind["limitations"],
            "cases": blind_cases_web,
        },
        "exp5": cfg_to_plain(cfg)["exp5"],
    }
    _compact_write(web_dir / "experiments.json", experiments_payload)

    # ---------- Chip lab ----------
    net_base = load_baseline_network(cfg)
    chip_lab_payload = _build_chip_lab(cfg, net_base, gauge_src["images"])
    _compact_write(web_dir / "chip_lab.json", chip_lab_payload)

    # ---------- Parity fixtures (built from the exported, rounded models) ----------
    parity_payload = _build_parity_fixtures(cfg, models_payload, web_images)
    _compact_write(web_dir / "parity_fixtures.json", parity_payload)

    # ---------- Test metrics (reported from the official test split) ----------
    test = get_split(cfg, "test")
    x_test = test.x()
    y_test = test.y
    net_robust = load_robust_network(cfg)
    plain_prob = plain_float_probs(plain_weights, x_test)
    acc_plain = accuracy(np.argmax(plain_prob, axis=1), y_test)
    _, prob_base = clean_forward(net_base, x_test)
    acc_base = accuracy(np.argmax(prob_base, axis=1), y_test)
    _, prob_robust = clean_forward(net_robust, x_test)
    acc_robust = accuracy(np.argmax(prob_robust, axis=1), y_test)
    test_metrics = {
        "split": "official MNIST test 10,000 (never used for training, early stopping, tuning, or difficulty selection)",
        "plain_float_accuracy": acc_plain,
        "baseline_memristor_clean_accuracy": acc_base,
        "variation_aware_memristor_clean_accuracy": acc_robust,
        "quantization_accuracy_gap_pp": (acc_base - acc_plain) * 100.0,
        "variation_aware_vs_baseline_clean_gap_pp": (acc_robust - acc_base) * 100.0,
        "note": "0% deviation, 64-level quantized differential conductance (bias digital). Quantization gap is reported separately from noise effects.",
    }
    write_json(results_dir / "test_metrics.json", test_metrics)

    # ---------- Manifest ----------
    fingerprint_src = json.dumps(experiments_payload, sort_keys=True, ensure_ascii=False) + json.dumps(
        spec_payload, sort_keys=True, ensure_ascii=False
    )
    fingerprint = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:16]
    figure_dir = results_dir / "figures"
    figure_files = sorted(str(p.relative_to(project_path(cfg, "results_dir")).as_posix()) for p in figure_dir.glob("*.png"))
    manifest = {
        "generated_at": generated_at,
        "project": cfg_to_plain(cfg)["project"],
        "version": "1.0.0",
        "fingerprint": fingerprint,
        "engine": "Python research engine (NumPy/PyTorch/SciPy/statsmodels/scikit-learn) → JSON → React display",
        "disclaimer": cfg.project.disclaimer,
        "config": cfg_to_plain(cfg),
        "data": {
            "sizes": data_manifest["sizes"],
            "label_counts": data_manifest["label_counts"],
            "split_seed": data_manifest["split_seed"],
            "policy": data_manifest["policy"],
            "train_validation_index_overlap": data_manifest["train_validation_index_overlap"],
            "hashes": data_manifest["hashes"],
        },
        "training": training_summary,
        "test_metrics": test_metrics,
        "web_parity": {
            "fixture_cases": len(parity_payload["cases"]),
            "reads_per_case": parity_payload["cases"][0]["n_reads"],
            "tolerance": parity_payload["tolerance"],
            "note": "The web simulation imports the same rounded model weights. Parity tests compare probabilities, logits and margins against Python fixtures.",
        },
        "files": {
            "models": "data/models.json",
            "gauge_images": "data/gauge_images.json",
            "experiments": "data/experiments.json",
            "chip_lab": "data/chip_lab.json",
            "parity_fixtures": "data/parity_fixtures.json",
        },
        "figures": figure_files,
        "results_artifacts": {
            "exp1_metrics": "results/exp1/exp1_metrics.csv",
            "exp1_inference": "results/exp1/exp1_inference.csv.gz",
            "exp2_metrics": "results/exp2/exp2_metrics.csv",
            "exp2_inference": "results/exp2/exp2_inference.csv.gz",
            "exp3_metrics": "results/exp3/exp3_metrics.csv",
            "exp3_inference": "results/exp3/exp3_inference.csv",
            "exp4_metrics": "results/exp4/exp4_metrics.csv",
            "exp4_inference": "results/exp4/exp4_inference.csv.gz",
            "blind_analysis_only": "results/blind/blind_analysis_only.json",
            "blind_answer_key": "results/blind/blind_answer_key.json",
            "blind_diagnosis_result": "results/blind/blind_diagnosis_result.json",
            "recommendations": "results/recommendations.json",
            "test_metrics": "results/test_metrics.json",
            "summary_report": "results/SUMMARY_REPORT.md",
        },
    }
    write_json(web_dir / "manifest.json", manifest)
    print(
        f"[export_web] wrote {len(WEB_FILES)} files to {web_dir}; fingerprint={fingerprint}; "
        f"test acc plain={acc_plain:.4f}, memristor={acc_base:.4f}, aware={acc_robust:.4f}",
        flush=True,
    )
    return manifest
