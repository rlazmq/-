"""Experiment 1: deviation level vs accuracy and judgment reproducibility."""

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
from .memristor import ChipReadModel, create_chip
from .metrics import (
    accuracy,
    flip_rate,
    judgment_flip_mask,
    pooled_within_sd,
    prediction,
    top2_from_probs,
    voting_decision,
)
from .rng import spawn_rng


def run_exp1(cfg: Config, force: bool = False) -> dict[str, Any]:
    out_dir = experiment_dir(cfg, "exp1")
    summary_path = out_dir / "exp1_summary.json"
    if summary_path.exists() and not force:
        return read_json(summary_path)

    master = int(cfg.seed)
    test = get_split(cfg, "test")
    x_test = test.x()
    y_test = test.y
    test_source_indices = test.indices
    n = len(y_test)
    repeats = int(cfg.exp1.primary_chip_repeats)
    compare_chips = int(cfg.exp1.compare_chips)
    network = load_baseline_network(cfg)

    records: list[dict[str, Any]] = []
    image_frames: list[pd.DataFrame] = []
    for mode in cfg.exp1.modes:
        for level in cfg.exp1.levels_pct:
            cid = condition_id(mode, level)
            read_std, device_std = deviation_std(level, mode)
            # Primary chip: repeated reads for repeatability and flip rate.
            primary_chip = create_chip(
                network,
                device_std,
                rng=spawn_rng(master, "exp1", mode, level, "primary_chip"),
                label=f"exp1-{cid}-primary",
            )
            read_model = ChipReadModel(network, primary_chip, x_test, read_std)
            read_rng = spawn_rng(master, "exp1", mode, level, "primary_reads")
            probs_reads = np.empty((repeats, n, 10), dtype=np.float64)
            for r in range(repeats):
                probs_reads[r] = read_model.read_probs(read_rng)
            preds_reads = prediction(probs_reads)  # (R, N)
            top = top2_from_probs(probs_reads)  # (R, N)
            margins = top["margin"].T  # (N, R)

            counts = np.zeros((n, 10), dtype=np.int64)
            for r in range(repeats):
                counts[np.arange(n), preds_reads[r]] += 1
            score_sums = np.sum(probs_reads, axis=0)
            majority = voting_decision(counts, score_sums)
            acc_each_read = [accuracy(preds_reads[r], y_test) for r in range(repeats)]
            flip_mask = judgment_flip_mask(preds_reads.T)
            mean_margin_each = np.mean(margins, axis=1)

            # Compare chips: one fresh read per chip.
            chip_preds = np.empty((n, compare_chips), dtype=np.int64)
            chip_margins = np.empty((n, compare_chips), dtype=np.float64)
            chip_accuracies: list[float] = []
            chip_stats: list[dict[str, Any]] = []
            for c in range(compare_chips):
                chip = create_chip(
                    network,
                    device_std,
                    rng=spawn_rng(master, "exp1", mode, level, "compare_chip", c),
                    label=f"exp1-{cid}-chip{c}",
                )
                rm = ChipReadModel(network, chip, x_test, read_std)
                p = rm.read_probs(spawn_rng(master, "exp1", mode, level, "compare_read", c))
                chip_preds[:, c] = prediction(p)
                chip_margins[:, c] = top2_from_probs(p)["margin"]
                chip_accuracies.append(accuracy(chip_preds[:, c], y_test))
                chip_stats.append(
                    {
                        "chip": c,
                        "device_clipped_cells": chip.clipped_cells,
                        "expected_read_clipped_cells_per_read": rm.expected_read_clipped_cells,
                        **chip.stats(),
                    }
                )
            chip_majority_counts = np.zeros((n, 10), dtype=np.int64)
            for c in range(compare_chips):
                chip_majority_counts[np.arange(n), chip_preds[:, c]] += 1
            chip_majority = voting_decision(chip_majority_counts)

            record = {
                "condition_id": cid,
                "mode": mode,
                "level_pct": level,
                "read_sd_pct": round(read_std * 100, 3),
                "device_sd_pct": round(device_std * 100, 3),
                "n_test_images": n,
                "primary_chip_repeats": repeats,
                "compare_chips": compare_chips,
                "accuracy_read_mean": float(np.mean(acc_each_read)),
                "accuracy_first_read": float(acc_each_read[0]),
                "accuracy_majority_10": float(accuracy(majority, y_test)),
                "flip_rate": float(np.mean(flip_mask)),
                "mean_margin": float(np.mean(margins)),
                "repeat_margin_sd_pooled": pooled_within_sd(margins, ddof=1),
                "chip_accuracy_mean": float(np.mean(chip_accuracies)),
                "chip_majority_accuracy": float(accuracy(chip_majority, y_test)),
                "chip_disagreement_rate": flip_rate(chip_preds),
                "device_clipped_cells_primary": int(primary_chip.clipped_cells),
                "device_clipped_pct_primary": float(100.0 * primary_chip.clipped_cells / max(primary_chip.total_cells, 1)),
                "read_expected_clipped_cells_per_read_primary": float(read_model.expected_read_clipped_cells),
                "read_expected_clipped_pct_per_read_primary": float(
                    100.0 * read_model.expected_read_clipped_cells / max(primary_chip.total_cells, 1)
                ),
                "primary_chip_stats": primary_chip.stats(),
                "clipping_enabled": True,
            }
            records.append(record)
            image_frames.append(
                pd.DataFrame(
                    {
                        "condition_id": cid,
                        "mode": mode,
                        "level_pct": level,
                        "test_index": test_source_indices,
                        "true_label": y_test,
                        "pred_first_read": preds_reads[0],
                        "pred_majority_10": majority,
                        "flip_across_10_reads": flip_mask.astype(np.int8),
                        "correct_first_read": (preds_reads[0] == y_test).astype(np.int8),
                        "correct_majority_10": (majority == y_test).astype(np.int8),
                        "mean_margin_10_reads": mean_margin_each,
                        "margin_sd_10_reads": np.std(margins, axis=1, ddof=1),
                        "chip_disagree_across_10_chips": np.any(chip_preds != chip_preds[:, :1], axis=1).astype(np.int8),
                    }
                )
            )
            print(
                f"[exp1] {cid}: acc_read={record['accuracy_read_mean']:.4f} "
                f"acc_maj={record['accuracy_majority_10']:.4f} flip={record['flip_rate']:.4f} "
                f"chip_disagree={record['chip_disagreement_rate']:.4f} "
                f"clip(dev/read)={record['device_clipped_cells_primary']}/"
                f"{record['read_expected_clipped_cells_per_read_primary']:.1f}",
                flush=True,
            )

    metrics_df = pd.DataFrame(records)
    inference_df = pd.concat(image_frames, ignore_index=True)
    metrics_df.to_csv(out_dir / "exp1_metrics.csv", index=False)
    inference_df.to_csv(out_dir / "exp1_inference.csv.gz", index=False, compression="gzip")

    summary = {
        "experiment": "exp1",
        "title": cfg.exp1.name,
        "description": "최종 평가용 MNIST 10,000장. 한 기준 칩에서 이미지마다 10회 반복 추론, 별도로 10개 칩에서 이미지마다 1회 추론.",
        "model": "baseline_memristor (일반 학습 784-128-10 + 64단계 차동 멤리스터 양자화)",
        "split_used": "test (official MNIST test 10,000)",
        "test_used_for_tuning": False,
        "seed": master,
        "definitions": {
            "flip_rate": "한 기준 칩에서 같은 이미지의 10회 판정이 모두 같지 않은 이미지의 비율",
            "chip_disagreement_rate": "10개 칩에 같은 이미지를 1회씩 읽었을 때 10개 판정이 모두 같지 않은 이미지의 비율",
            "accuracy_read_mean": "기준 칩의 10회 읽기 정확도의 평균",
            "accuracy_majority_10": "기준 칩의 10회 다수결 정확도 (동률은 확률합, 다음은 작은 숫자)",
            "mean_margin": "소프트맥스 1등 확률 - 2등 확률의 전체 평균",
            "read_clipping_count": "읽기 편차는 셀별 절단 정규분포 모멘트로 계산하므로 읽기 1회당 기대 클리핑 셀 수로 기록",
        },
        "conditions": records,
        "files": {
            "metrics_csv": "results/exp1/exp1_metrics.csv",
            "inference_csv_gz": "results/exp1/exp1_inference.csv.gz",
            "figures": [
                "results/figures/exp1_accuracy_vs_deviation.png",
                "results/figures/exp1_flip_chip_disagreement_vs_deviation.png",
            ],
        },
        "caveat": "가상 멤리스터 모델의 시뮬레이션 결과이며 실제 칩 측정값이 아니다. 편차 수준과 전도도 범위는 잠정 설정값이다.",
    }
    write_json(summary_path, summary)
    save_experiment_config(cfg, out_dir)
    try:
        from .plots import plot_exp1

        plot_exp1(cfg, summary)
    except Exception as exc:  # plots should not invalidate completed experiment
        print(f"[exp1] plotting skipped: {exc}", flush=True)
    return summary
