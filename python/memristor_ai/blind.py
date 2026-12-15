"""Blind diagnostic test sets: separate analysis-only data and answer key.

The automated classifier is a pipeline check. A real human blind test by team
members must still be run separately.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .common import (
    condition_id,
    experiment_dir,
    load_baseline_network,
    read_json,
    save_experiment_config,
    to_json_safe,
    write_json,
)
from .config import Config, deviation_std, project_path
from .exp3 import load_gauge_selection
from .gauge import analyze_gauge, json_safe_gauge
from .memristor import ChipReadModel, create_chip
from .metrics import top2_from_probs
from .rng import spawn_rng


def _blind_choice(rng: np.random.Generator, levels: list[Any]) -> list[tuple[str, float]]:
    modes = ["read", "device", "both"]
    nonzero = [float(l) for l in levels if float(l) > 0]
    chosen: list[tuple[str, float]] = []
    for mode in modes:
        chosen.append((mode, float(rng.choice(nonzero))))
    remaining = [(m, l) for m in modes for l in nonzero if (m, l) not in chosen]
    extra_idx = rng.choice(len(remaining), size=5 - len(chosen), replace=False)
    for idx in sorted(extra_idx.tolist()):
        chosen.append(remaining[idx])
    order = rng.permutation(len(chosen))
    return [chosen[int(i)] for i in order]


def _diagnostic_features(result: dict[str, Any]) -> list[float]:
    sigma = result["sigma"]
    return [
        float(np.log(max(float(sigma["repeat"]), 0.0) + 1e-6)),
        float(np.log(max(float(sigma["chip_related"]), 0.0) + 1e-6)),
        float(result["percent_study_variation_gauge"]) / 100.0,
    ]


def _blind_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    k = result["kappa"]
    return {
        "variance_components": result["variance_components"],
        "sigma": result["sigma"],
        "percent_contribution": result["percent_contribution"],
        "percent_study_variation_gauge": result["percent_study_variation_gauge"],
        "shares_of_gauge": result["shares_of_gauge"],
        "distinct_categories_ndc": result["distinct_categories_ndc"],
        "capability_index_snr": result["capability_index_snr"],
        "judgment_metrics": result["judgment_metrics"],
        "kappa_summary": {
            "within_chip_mean_fleiss_kappa": k["within_chip"]["mean_fleiss_kappa"],
            "between_chip_fleiss_kappa": k["between_chip"]["fleiss_kappa"]["kappa"],
            "between_chip_pairwise_cohen_kappa": k["between_chip"]["pairwise_cohen"]["kappa"],
            "against_truth_mean_cohen_kappa": k["against_truth"]["mean_cohen_kappa"],
            "pooled_chip_majority_accuracy": k["against_truth"]["pooled_majority_accuracy"],
        },
        "difficulty_breakdown": result["difficulty_breakdown"],
    }


def _relative_size(level: float) -> str:
    if level <= 2:
        return "low"
    if level <= 10:
        return "medium"
    return "high"


def run_blind(cfg: Config, force: bool = False) -> dict[str, Any]:
    out_dir = experiment_dir(cfg, "blind")
    diagnosis_path = out_dir / "blind_diagnosis_result.json"
    if diagnosis_path.exists() and not force:
        return read_json(diagnosis_path)

    master = int(cfg.seed)
    exp3_path = project_path(cfg, "results_dir") / "exp3" / "exp3_summary.json"
    if not exp3_path.exists():
        raise FileNotFoundError("Experiment 3 must be completed before the blind test reference is built.")
    exp3 = read_json(exp3_path)
    images, x_sel, y_sel, _ = load_gauge_selection(cfg)
    difficulties = [img["difficulty"] for img in images]
    true_labels = np.array([img["true_label"] for img in images], dtype=np.int64)
    image_ids = np.array([img["image_id"] for img in images], dtype=np.int64)
    n_images = len(images)
    chips = int(cfg.blind.chips)
    repeats = int(cfg.blind.repeats)
    network = load_baseline_network(cfg)

    rng_cases = np.random.default_rng(int(cfg.blind.selection_seed))
    selected = _blind_choice(rng_cases, list(cfg.memristor.deviation_levels_pct))
    # Ensure exactly 5 distinct conditions.
    if len(set(selected)) != 5:
        raise AssertionError("Blind case selection must produce 5 distinct conditions")

    analysis_cases: list[dict[str, Any]] = []
    answer_cases: list[dict[str, Any]] = []
    measurement_frames: list[pd.DataFrame] = []
    diagnostics_by_case: dict[int, dict[str, Any]] = {}

    for idx, (mode, level) in enumerate(selected, start=1):
        read_std, device_std = deviation_std(level, mode)
        rows: list[dict[str, Any]] = []
        for c in range(chips):
            chip = create_chip(
                network,
                device_std,
                rng=spawn_rng(master, "blind", "case", idx, "chip", c),
                label=f"blind-case{idx}-chip{c}",
            )
            rm = ChipReadModel(network, chip, x_sel, read_std)
            read_rng = spawn_rng(master, "blind", "case", idx, "reads", c)
            for r in range(repeats):
                probs = rm.read_probs(read_rng)
                top = top2_from_probs(probs)
                for i in range(n_images):
                    pred = int(top["top1"][i])
                    true = int(true_labels[i])
                    rows.append(
                        {
                            "case_id": idx,
                            "image_id": int(image_ids[i]),
                            "difficulty": difficulties[i],
                            "true_label": true,
                            "chip_id": c,
                            "repeat": r,
                            "pred": pred,
                            "margin": float(top["margin"][i]),
                            "correct": int(pred == true),
                        }
                    )
        df = pd.DataFrame(rows)
        measurement_frames.append(df[["case_id", "image_id", "difficulty", "true_label", "chip_id", "repeat", "pred", "margin"]])
        gauge_result = json_safe_gauge(analyze_gauge(df))
        diagnostics_by_case[idx] = gauge_result
        features = _diagnostic_features(gauge_result)
        analysis_cases.append(
            {
                "case_id": idx,
                "design": gauge_result["design"],
                "diagnostic_features": {
                    "feature_names": ["log_repeat_sd", "log_chip_related_sd", "study_variation_gauge_fraction"],
                    "values": features,
                },
                "diagnostics": _blind_diagnostics(gauge_result),
            }
        )
        answer_cases.append(
            {
                "case_id": idx,
                "mode": mode,
                "level_pct": level,
                "condition_id": condition_id(mode, level),
                "read_sd_pct": round(read_std * 100, 3),
                "device_sd_pct": round(device_std * 100, 3),
            }
        )
        print(f"[blind] case {idx}: hidden condition prepared ({cid_for_log(mode, level)})", flush=True)

    measurements = pd.concat(measurement_frames, ignore_index=True)
    measurements.to_csv(out_dir / "blind_measurements.csv.gz", index=False, compression="gzip")

    analysis_payload = {
        "experiment": "blind_analysis_only",
        "description": "블라인드 진단 참가자에게 제공하는 분석 전용 데이터. 실제 편차 종류와 크기는 blind_answer_key.json에 분리되어 있다.",
        "n_cases": len(analysis_cases),
        "design": {"n_images": n_images, "n_chips": chips, "n_repeats": repeats, "n_observations_per_case": n_images * chips * repeats},
        "identifier_note": "case_id 1~5는 무작위 순서이며 편차 조건과 대응하지 않는다.",
        "cases": analysis_cases,
    }
    answer_payload = {
        "experiment": "blind_answer_key",
        "warning": "이 파일은 정답이다. 진단 참가자에게 미리 보여주지 않는다.",
        "selection_seed": int(cfg.blind.selection_seed),
        "cases": answer_cases,
    }
    write_json(out_dir / "blind_analysis_only.json", analysis_payload)
    write_json(out_dir / "blind_answer_key.json", answer_payload)

    # Automated nearest-neighbour classifier trained on the experiment-3 diagnostic grid.
    ref_conditions = list(exp3["conditions"].values())
    ref_features = np.array([_diagnostic_features(c) for c in ref_conditions], dtype=np.float64)
    scaler = StandardScaler().fit(ref_features)
    scaled_ref = scaler.transform(ref_features)
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(scaled_ref)
    blind_features = np.array([c["diagnostic_features"]["values"] for c in analysis_cases], dtype=np.float64)
    scaled_blind = scaler.transform(blind_features)
    distances, indices = nn.kneighbors(scaled_blind)

    predicted_cases: list[dict[str, Any]] = []
    for i, ans in enumerate(answer_cases):
        ref = ref_conditions[int(indices[i, 0])]
        pred_mode = ref["mode"]
        pred_level = float(ref["level_pct"])
        exact_mode = pred_mode == ans["mode"]
        exact_level = abs(pred_level - ans["level_pct"]) < 1e-9
        rel_ok = _relative_size(pred_level) == _relative_size(ans["level_pct"])
        predicted_cases.append(
            {
                "case_id": ans["case_id"],
                "predicted_mode": pred_mode,
                "predicted_level_pct": pred_level,
                "predicted_relative_size": _relative_size(pred_level),
                "nearest_reference_condition": condition_id(pred_mode, pred_level),
                "feature_distance": float(distances[i, 0]),
                "mode_correct": bool(exact_mode),
                "level_correct": bool(exact_level),
                "relative_size_correct": bool(rel_ok),
                "condition_correct": bool(exact_mode and exact_level),
            }
        )
    n = len(answer_cases)
    result = {
        "experiment": "blind_diagnosis_result",
        "automated_classifier": {
            "method": cfg.blind.classifier,
            "reference": "experiment 3 diagnostic grid (same 30 images and model assumptions)",
            "feature_names": ["log(sigma_repeat + 1e-6)", "log(sigma_chip_related + 1e-6)", "study_variation_gauge / 100"],
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
        },
        "n_cases": n,
        "accuracy_mode": float(np.mean([p["mode_correct"] for p in predicted_cases])),
        "accuracy_level_exact": float(np.mean([p["level_correct"] for p in predicted_cases])),
        "accuracy_relative_size": float(np.mean([p["relative_size_correct"] for p in predicted_cases])),
        "accuracy_condition_exact": float(np.mean([p["condition_correct"] for p in predicted_cases])),
        "relative_size_bins": {"low": "1% or 2%", "medium": "5% or 10%", "high": "20%"},
        "cases": [{**a, **p} for a, p in zip(answer_cases, predicted_cases)],
        "human_blind_test": {
            "performed": False,
            "note": "자동 분류기 검증만 수행했다. 팀원이 blind_analysis_only.json만 보고 진단한 뒤 blind_answer_key.json과 비교하는 실제 블라인드 테스트가 필요하다.",
        },
        "limitations": [
            "참조 격자와 블라인드 세트가 같은 30장 이미지, 같은 기준 모델, 같은 편차 모델을 사용하므로 독립적인 외부 검증이 아니다.",
            "자동 분류기는 진단 파이프라인이 편차 종류와 크기를 구별할 수 있는지 확인하는 최소 점검이다. 사람의 블라인드 진단 정확도를 대신하지 않는다.",
            "편차 수준이 1%, 2%처럼 작으면 진단 특징이 겹쳐 수준 추정이 틀릴 수 있다.",
        ],
    }
    write_json(diagnosis_path, result)
    write_json(out_dir / "blind_summary.json", {**result, "files": {
        "analysis_only": "results/blind/blind_analysis_only.json",
        "answer_key": "results/blind/blind_answer_key.json",
        "measurements_csv_gz": "results/blind/blind_measurements.csv.gz",
    }})
    save_experiment_config(cfg, out_dir)
    print(
        f"[blind] auto diagnosis: mode={result['accuracy_mode']:.2f} exact_level={result['accuracy_level_exact']:.2f} "
        f"relative_size={result['accuracy_relative_size']:.2f}",
        flush=True,
    )
    return result


def cid_for_log(mode: str, level: float) -> str:
    """Internal log helper. The public analysis payload never includes this value per case."""
    return condition_id(mode, level)
