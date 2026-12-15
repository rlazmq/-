"""Experiment 3: AI-chip Gauge R&R health check on 30 validation images."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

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
from .data import get_split
from .gauge import analyze_gauge, json_safe_gauge, statsmodels_anova_crosscheck
from .memristor import ChipReadModel, clean_forward, create_chip
from .metrics import accuracy, top2_from_probs
from .rng import spawn_rng


def build_gauge_selection(cfg: Config) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any]]:
    """Select 10 easy, 10 normal and 10 hard images using validation margins only."""

    validation = get_split(cfg, "validation")
    x_val = validation.x()
    y_val = validation.y
    network = load_baseline_network(cfg)
    _, probs = clean_forward(network, x_val)
    top = top2_from_probs(probs)
    margins = top["margin"]
    n = len(y_val)
    per = int(cfg.exp3.images_per_difficulty)
    order = np.lexsort((np.arange(n), margins))  # ascending margin, tie validation position ascending
    mid_start = (n - per) // 2
    positions_by_difficulty = {
        "easy": order[-per:][::-1],  # highest margin first
        "normal": order[mid_start : mid_start + per],
        "hard": order[:per],  # lowest margin first
    }
    used = np.concatenate(list(positions_by_difficulty.values()))
    if len(np.unique(used)) != 3 * per:
        raise AssertionError("Difficulty groups overlap")
    images: list[dict[str, Any]] = []
    p = 0
    for difficulty in ("easy", "normal", "hard"):
        for pos in positions_by_difficulty[difficulty]:
            pos = int(pos)
            images.append(
                {
                    "image_id": p,
                    "difficulty": difficulty,
                    "validation_pos": pos,
                    "validation_index": int(validation.indices[pos]),
                    "true_label": int(y_val[pos]),
                    "clean_margin": float(margins[pos]),
                    "clean_top1": int(top["top1"][pos]),
                    "clean_top2": int(top["top2"][pos]),
                    "pixels": validation.x_uint8[pos].astype(int).tolist(),
                }
            )
            p += 1
    positions = np.array([img["validation_pos"] for img in images], dtype=np.int64)
    x_sel = x_val[positions]
    y_sel = y_val[positions].astype(np.int64)
    selection_meta = {
        "split": "validation",
        "baseline_model": "general-trained memristor network at 0% deviation (64-level quantized)",
        "metric": "softmax top-1 minus top-2 margin on validation",
        "rule": cfg.exp3.difficulty_rule,
        "total_validation_images": n,
        "images_per_difficulty": per,
        "order_within_groups": {"easy": "highest margin first", "normal": "middle ranks ascending", "hard": "lowest margin first"},
        "clean_accuracy_on_30": accuracy(np.array([img["clean_top1"] for img in images]), y_sel),
        "margin_summary_by_difficulty": {
            difficulty: {
                "mean_clean_margin": float(np.mean([img["clean_margin"] for img in images if img["difficulty"] == difficulty])),
                "min_clean_margin": float(np.min([img["clean_margin"] for img in images if img["difficulty"] == difficulty])),
                "max_clean_margin": float(np.max([img["clean_margin"] for img in images if img["difficulty"] == difficulty])),
            }
            for difficulty in ("easy", "normal", "hard")
        },
        "images": images,
    }
    return selection_meta, x_sel, y_sel, {"positions": positions}


def load_gauge_selection(cfg: Config) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, dict[str, Any]]:
    path = experiment_dir(cfg, "exp3") / "gauge_images.json"
    if not path.exists():
        raise FileNotFoundError("gauge_images.json not found. Run experiment 3 first.")
    meta = read_json(path)
    images = meta["images"]
    validation = get_split(cfg, "validation")
    positions = np.array([img["validation_pos"] for img in images], dtype=np.int64)
    x_val = validation.x()
    return images, x_val[positions], validation.y[positions].astype(np.int64), meta


def _flatten_metrics(cid: str, mode: str, level: float, entry: dict[str, Any]) -> dict[str, Any]:
    vc = entry["variance_components"]
    pc = entry["percent_contribution"]
    sh = entry["shares_of_gauge"]
    sg = entry["sigma"]
    jm = entry["judgment_metrics"]
    k = entry["kappa"]
    return {
        "condition_id": cid,
        "mode": mode,
        "level_pct": level,
        "read_sd_pct": entry["read_sd_pct"],
        "device_sd_pct": entry["device_sd_pct"],
        "sigma_repeat": sg["repeat"],
        "sigma_chip": sg["chip"],
        "sigma_interaction": sg["interaction"],
        "sigma_image": sg["image"],
        "sigma_gauge": sg["gauge"],
        "var_image": vc["image"],
        "var_chip": vc["chip"],
        "var_interaction": vc["interaction"],
        "var_repeat": vc["repeat"],
        "pct_image": pc["image"],
        "pct_chip": pc["chip"],
        "pct_interaction": pc["interaction"],
        "pct_repeat": pc["repeat"],
        "pct_gauge": pc["gauge"],
        "share_gauge_repeat": sh["repeat"],
        "share_gauge_chip": sh["chip"],
        "share_gauge_interaction": sh["interaction"],
        "share_gauge_chip_related": sh["chip_related"],
        "percent_study_variation_gauge": entry["percent_study_variation_gauge"],
        "distinct_categories_ndc": entry["distinct_categories_ndc"],
        "capability_index_snr": entry["capability_index_snr"],
        "flip_rate_within_chip": jm["flip_rate_within_chip"],
        "chip_disagreement_rate_chip_majority": jm["chip_disagreement_rate_chip_majority"],
        "chip_disagreement_rate_first_read": jm["chip_disagreement_rate_first_read"],
        "within_repeat_margin_sd_pooled": jm["within_repeat_margin_sd_pooled"],
        "within_chip_mean_fleiss_kappa": k["within_chip"]["mean_fleiss_kappa"],
        "between_chip_fleiss_kappa": k["between_chip"]["fleiss_kappa"]["kappa"],
        "between_chip_pairwise_cohen_kappa": k["between_chip"]["pairwise_cohen"]["kappa"],
        "between_chip_mean_raw_agreement": k["between_chip"]["pairwise_cohen"]["mean_raw_agreement"],
        "against_truth_mean_cohen_kappa": k["against_truth"]["mean_cohen_kappa"],
        "pooled_first_read_accuracy": jm["pooled_first_read_accuracy"],
        "pooled_chip_majority_accuracy": jm["pooled_chip_majority_accuracy"],
        "device_clipped_cells_sum_10chips": entry["clipping"]["device_clipped_cells_sum"],
        "device_clipped_pct_mean": entry["clipping"]["device_clipped_pct_mean"],
        "read_expected_clipped_cells_per_read_mean": entry["clipping"]["read_expected_clipped_cells_per_read_mean"],
    }


def run_exp3(cfg: Config, force: bool = False) -> dict[str, Any]:
    out_dir = experiment_dir(cfg, "exp3")
    summary_path = out_dir / "exp3_summary.json"
    if summary_path.exists() and not force:
        return read_json(summary_path)

    master = int(cfg.seed)
    selection_meta, x_sel, y_sel, _ = build_gauge_selection(cfg)
    write_json(out_dir / "gauge_images.json", selection_meta)
    images = selection_meta["images"]
    image_ids = np.array([img["image_id"] for img in images], dtype=np.int64)
    difficulties = [img["difficulty"] for img in images]
    true_labels = np.array([img["true_label"] for img in images], dtype=np.int64)
    n_images = len(images)
    chips = int(cfg.exp3.chips)
    repeats = int(cfg.exp3.repeats)
    network = load_baseline_network(cfg)

    conditions: dict[str, Any] = {}
    metrics_rows: list[dict[str, Any]] = []
    inference_frames: list[pd.DataFrame] = []
    default_cid = condition_id(str(cfg.exp3.default_mode), cfg.exp3.default_level_pct)
    default_df: pd.DataFrame | None = None

    for mode in cfg.exp3.modes:
        for level in cfg.exp3.levels_pct:
            cid = condition_id(mode, level)
            read_std, device_std = deviation_std(level, mode)
            rows: list[dict[str, Any]] = []
            clipped_sum = 0
            clipped_pct_values: list[float] = []
            read_clip_values: list[float] = []
            for c in range(chips):
                chip = create_chip(
                    network,
                    device_std,
                    rng=spawn_rng(master, "exp3", mode, level, "chip", c),
                    label=f"exp3-{cid}-chip{c}",
                )
                rm = ChipReadModel(network, chip, x_sel, read_std)
                read_rng = spawn_rng(master, "exp3", mode, level, "reads", c)
                clipped_sum += chip.clipped_cells
                clipped_pct_values.append(100.0 * chip.clipped_cells / max(chip.total_cells, 1))
                read_clip_values.append(rm.expected_read_clipped_cells)
                for r in range(repeats):
                    probs = rm.read_probs(read_rng)
                    top = top2_from_probs(probs)
                    for i in range(n_images):
                        pred = int(top["top1"][i])
                        true = int(true_labels[i])
                        rows.append(
                            {
                                "condition_id": cid,
                                "mode": mode,
                                "level_pct": level,
                                "image_id": int(image_ids[i]),
                                "difficulty": difficulties[i],
                                "true_label": true,
                                "chip_id": c,
                                "repeat": r,
                                "pred": pred,
                                "correct": int(pred == true),
                                "top1_label": int(top["top1"][i]),
                                "top2_label": int(top["top2"][i]),
                                "top1_prob": float(top["s1"][i]),
                                "top2_prob": float(top["s2"][i]),
                                "margin": float(top["margin"][i]),
                            }
                        )
            df = pd.DataFrame(rows)
            inference_frames.append(df)
            gauge_result = json_safe_gauge(analyze_gauge(df))
            entry = {
                **gauge_result,
                "mode": mode,
                "level_pct": level,
                "read_sd_pct": round(read_std * 100, 3),
                "device_sd_pct": round(device_std * 100, 3),
                "clipping": {
                    "device_clipped_cells_sum": int(clipped_sum),
                    "device_clipped_pct_mean": float(np.mean(clipped_pct_values)),
                    "read_expected_clipped_cells_per_read_mean": float(np.mean(read_clip_values)),
                    "note": "10개 칩의 합계/평균. 읽기 편차는 모멘트 계산이므로 읽기 1회당 기대 클리핑 셀 수로 기록.",
                },
                "within_repeat_sd_pooled": gauge_result["judgment_metrics"]["within_repeat_margin_sd_pooled"],
            }
            conditions[cid] = entry
            metrics_rows.append(_flatten_metrics(cid, mode, level, entry))
            if cid == default_cid:
                default_df = df
            print(
                f"[exp3] {cid}: repeat_sd={entry['sigma']['repeat']:.4f} chip_sd={entry['sigma']['chip']:.4f} "
                f"gauge%={entry['percent_contribution']['gauge']:.2f} flip={entry['judgment_metrics']['flip_rate_within_chip']:.3f} "
                f"kappa_in={entry['kappa']['within_chip']['mean_fleiss_kappa']}",
                flush=True,
            )

    inference_df = pd.concat(inference_frames, ignore_index=True)
    inference_df.to_csv(out_dir / "exp3_inference.csv", index=False)
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / "exp3_metrics.csv", index=False)

    crosscheck: dict[str, Any] | None = None
    if default_df is not None:
        sm = statsmodels_anova_crosscheck(default_df)
        closed = sm["closed_form_ss"]
        sm_ss = sm["statsmodels_ss"]
        diffs = [
            abs(closed["image"] - sm_ss["C(image_id)"]),
            abs(closed["chip"] - sm_ss["C(chip_id)"]),
            abs(closed["interaction"] - sm_ss["C(image_id):C(chip_id)"]),
            abs(closed["residual"] - sm_ss["Residual"]),
        ]
        sm["max_abs_ss_difference"] = float(max(diffs))
        sm["condition_id"] = default_cid
        crosscheck = sm
        print(f"[exp3] statsmodels ANOVA crosscheck on {default_cid}: max |SS diff|={sm['max_abs_ss_difference']:.3e}", flush=True)

    summary = {
        "experiment": "exp3",
        "title": cfg.exp3.name,
        "description": "검증 데이터에서 고른 이미지 30장(쉬움 10, 보통 10, 어려움 10) × 가상 칩 10개 × 칩마다 5회 반복 읽기 = 1,500회 관측. 판정 여유(소프트맥스 1등-2등)를 사진, 칩, 사진×칩 상호작용, 반복 읽기로 분해.",
        "split_used": "validation only (gauge_images.json)",
        "test_data_used": False,
        "seed": master,
        "design": {"n_images": n_images, "n_chips": chips, "n_repeats": repeats, "n_observations": n_images * chips * repeats},
        "selection": {k: v for k, v in selection_meta.items() if k != "images"},
        "default_condition": default_cid,
        "methods": {
            "variance_model": "y_ijk = mu + image_i + chip_j + (image x chip)_ij + error_ijk; balanced two-way random-effects ANOVA",
            "variance_components": "repeat=MS_error; interaction=(MS_AB-MS_error)/r; chip=(MS_chip-MS_AB)/(I*r); image=(MS_image-MS_AB)/(C*r); negative estimates truncated to 0",
            "gauge_variance": "chip + interaction + repeat",
            "percent_contribution": "100 * sigma2_component / total_sigma2",
            "aiag_style_study_variation": "100 * sqrt(gauge_variance / total_variance) (heuristic reference, not a certified AIAG study)",
            "ndc": "floor(1.41 * sigma_image / sigma_gauge); None if gauge variance is 0",
            "capability_index_snr": "sigma_image / sigma_gauge (project-specific signal-to-noise ratio; not an AIAG standard index)",
            "flip_rate_within_chip": "fraction of image x chip cells whose 5 repeated predictions are not all equal",
            "chip_disagreement_rate": "fraction of images where the 10 chip-majority labels are not all equal",
            "within_chip_fleiss": "for each chip: 30 items x 5 reads, then mean over chips",
            "between_chip_fleiss": "for each image: 10 chip-majority labels; ties in majority use smallest digit",
            "between_chip_pairwise_cohen": "mean Cohen's kappa over all 45 chip pairs using chip-majority labels",
            "against_truth_cohen": "for each chip: Cohen's kappa between chip-majority labels and true digits, then mean over chips",
            "clipping": "device clipping is exact at chip creation; read clipping is the expected number of clipped cells per read from truncated-normal moments",
        },
        "conditions": conditions,
        "statsmodels_anova_crosscheck": crosscheck,
        "kappa_limitations": conditions[default_cid]["kappa"]["limitations"] if default_cid in conditions else [],
        "files": {
            "metrics_csv": "results/exp3/exp3_metrics.csv",
            "inference_csv": "results/exp3/exp3_inference.csv",
            "gauge_images": "results/exp3/gauge_images.json",
            "figures": [
                "results/figures/exp3_variance_components.png",
                "results/figures/exp3_flip_kappa_vs_deviation.png",
            ],
        },
        "caveat": "Gauge R&R은 제조업 측정시스템 분석을 AI 칩 판정에 응용한 것이다. 30장의 검증 이미지와 10개 가상 칩으로 계산한 시뮬레이션이며 실제 칩 측정이 아니다. 분산 비율 임계값과 판정 능력 지수는 참고용 발견적 지표다.",
    }
    write_json(summary_path, summary)
    save_experiment_config(cfg, out_dir)
    try:
        from .plots import plot_exp3

        plot_exp3(cfg, summary)
    except Exception as exc:
        print(f"[exp3] plotting skipped: {exc}", flush=True)
    return summary
