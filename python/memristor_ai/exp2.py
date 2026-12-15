"""Experiment 2: fixed majority, adaptive majority, and variation-aware training."""

from __future__ import annotations

import gzip
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    condition_id,
    experiment_dir,
    load_baseline_network,
    load_robust_network,
    read_json,
    save_experiment_config,
    simulate_stopping_rule,
    write_json,
)
from .config import Config, deviation_std, project_path
from .data import get_split
from .memristor import ChipReadModel, create_chip
from .metrics import accuracy, judgment_flip_mask, voting_decision
from .rng import spawn_rng
from .tuning import load_tuning, threshold_for

METHOD_ORDER = [
    "fixed_1",
    "fixed_3",
    "fixed_5",
    "adaptive",
    "variation_aware",
    "variation_aware_fixed_3",
]


def _majority_over_trials(labels: np.ndarray) -> np.ndarray:
    """labels shape (trials, N); counts-only majority per image, ties smallest digit."""

    trials, n = labels.shape
    counts = np.zeros((n, 10), dtype=np.int64)
    for t in range(trials):
        counts[np.arange(n), labels[t]] += 1
    return np.argmax(counts, axis=1).astype(np.int8)


def _record_chip_method(
    method: str,
    trial_labels: np.ndarray,
    reads_per_trial: np.ndarray | int,
    y_test: np.ndarray,
    acc: dict[str, dict[str, float]],
    chip_rep_labels: dict[str, np.ndarray],
    chip_index: int,
    primary_stats: dict[str, dict[str, np.ndarray]],
) -> None:
    labels = np.asarray(trial_labels, dtype=np.int64)
    trials, n = labels.shape
    correct = labels == y_test[None, :]
    acc[method]["correct"] += int(np.sum(correct))
    acc[method]["decisions"] += int(labels.size)
    if isinstance(reads_per_trial, np.ndarray):
        reads = np.asarray(reads_per_trial, dtype=np.float64)
        per_image_reads = np.mean(reads, axis=0)
        reads_total = float(np.sum(reads))
    else:
        per_image_reads = np.full(n, float(reads_per_trial), dtype=np.float64)
        reads_total = float(reads_per_trial) * float(labels.size)
    acc[method]["reads_sum"] += reads_total
    acc[method]["reads_decisions"] += int(labels.size)
    flip_mask = np.any(labels != labels[:1, :], axis=0)
    acc[method]["flip_sum"] += int(np.sum(flip_mask))
    acc[method]["flip_denom"] += int(n)
    chip_rep_labels[method][chip_index] = _majority_over_trials(labels)
    if chip_index == 0:
        primary_stats[method]["correct_rate"] += np.mean(correct, axis=0)
        primary_stats[method]["flip"] += flip_mask.astype(np.float64)
        primary_stats[method]["mean_reads"] += per_image_reads


def run_exp2(cfg: Config, force: bool = False) -> dict[str, Any]:
    out_dir = experiment_dir(cfg, "exp2")
    summary_path = out_dir / "exp2_summary.json"
    if summary_path.exists() and not force:
        return read_json(summary_path)

    master = int(cfg.seed)
    test = get_split(cfg, "test")
    x_test = test.x()
    y_test = test.y
    n = len(y_test)
    trials = int(cfg.exp2.decision_trials)
    chips = int(cfg.exp2.chips)
    max_reads = int(cfg.exp2.max_reads)
    robust_fixed_k = int(cfg.exp2.variation_aware_fixed_3_reads)
    methods = list(cfg.exp2.methods)
    tuning = load_tuning(cfg)
    net_base = load_baseline_network(cfg)
    net_robust = load_robust_network(cfg)

    metric_records: list[dict[str, Any]] = []
    conditions_summary: list[dict[str, Any]] = []
    inference_path = out_dir / "exp2_inference.csv.gz"
    header_written = False
    with gzip.open(inference_path, "wt", encoding="utf-8", newline="") as inference_fh:
        for mode in cfg.exp2.modes:
            for level in cfg.exp2.levels_pct:
                cid = condition_id(mode, level)
                read_std, device_std = deviation_std(level, mode)
                adaptive_threshold = threshold_for(tuning, mode, level)

                acc: dict[str, dict[str, float]] = {
                    m: {
                        "correct": 0,
                        "decisions": 0,
                        "flip_sum": 0,
                        "flip_denom": 0,
                        "reads_sum": 0.0,
                        "reads_decisions": 0,
                    }
                    for m in methods
                }
                chip_rep = {m: np.empty((chips, n), dtype=np.int8) for m in methods}
                primary_stats = {
                    m: {
                        "correct_rate": np.zeros(n, dtype=np.float64),
                        "flip": np.zeros(n, dtype=np.float64),
                        "mean_reads": np.zeros(n, dtype=np.float64),
                    }
                    for m in methods
                }

                for c in range(chips):
                    # ---- Baseline model: fixed 1/3/5 and adaptive majority ----
                    chip = create_chip(
                        net_base,
                        device_std,
                        rng=spawn_rng(master, "exp2", mode, level, "chip", c),
                        label=f"exp2-{cid}-chip{c}",
                    )
                    read_model = ChipReadModel(net_base, chip, x_test, read_std)
                    read_rng = spawn_rng(master, "exp2", mode, level, "reads", c)
                    baseline_labels = {
                        "fixed_1": np.empty((trials, n), dtype=np.int8),
                        "fixed_3": np.empty((trials, n), dtype=np.int8),
                        "fixed_5": np.empty((trials, n), dtype=np.int8),
                        "adaptive": np.empty((trials, n), dtype=np.int8),
                    }
                    adaptive_reads = np.empty((trials, n), dtype=np.int16)
                    row_idx = np.arange(n)
                    for t in range(trials):
                        probs_seq = np.empty((max_reads, n, 10), dtype=np.float64)
                        for r in range(max_reads):
                            probs_seq[r] = read_model.read_probs(read_rng)
                        preds_seq = np.argmax(probs_seq, axis=2)  # (K, N)
                        baseline_labels["fixed_1"][t] = preds_seq[0]
                        for k, method_name in ((3, "fixed_3"), (5, "fixed_5")):
                            counts = np.zeros((n, 10), dtype=np.int64)
                            for r in range(k):
                                counts[row_idx, preds_seq[r]] += 1
                            sums = np.sum(probs_seq[:k], axis=0)
                            baseline_labels[method_name][t] = voting_decision(counts, sums)
                        lab, used = simulate_stopping_rule(probs_seq, adaptive_threshold, max_reads=max_reads)
                        baseline_labels["adaptive"][t] = lab
                        adaptive_reads[t] = used
                    for m, reads_value in (
                        ("fixed_1", 1),
                        ("fixed_3", 3),
                        ("fixed_5", 5),
                        ("adaptive", adaptive_reads),
                    ):
                        _record_chip_method(
                            m, baseline_labels[m], reads_value, y_test, acc, chip_rep, c, primary_stats
                        )

                    # ---- Variation-aware model: single read and 3-read majority ----
                    chip_r = create_chip(
                        net_robust,
                        device_std,
                        rng=spawn_rng(master, "exp2", "robust", mode, level, "chip", c),
                        label=f"exp2-{cid}-robust-chip{c}",
                    )
                    rm_r = ChipReadModel(net_robust, chip_r, x_test, read_std)
                    robust_labels = {
                        "variation_aware": np.empty((trials, n), dtype=np.int8),
                        "variation_aware_fixed_3": np.empty((trials, n), dtype=np.int8),
                    }
                    rng_1 = spawn_rng(master, "exp2", "robust", mode, level, "single_reads", c)
                    for t in range(trials):
                        probs = rm_r.read_probs(rng_1)
                        robust_labels["variation_aware"][t] = np.argmax(probs, axis=1)
                    rng_3 = spawn_rng(master, "exp2", "robust", mode, level, "fixed3_reads", c)
                    for t in range(trials):
                        counts = np.zeros((n, 10), dtype=np.int64)
                        sums = np.zeros((n, 10), dtype=np.float64)
                        for r in range(robust_fixed_k):
                            probs = rm_r.read_probs(rng_3)
                            counts[row_idx, np.argmax(probs, axis=1)] += 1
                            sums += probs
                        robust_labels["variation_aware_fixed_3"][t] = voting_decision(counts, sums)
                    _record_chip_method(
                        "variation_aware",
                        robust_labels["variation_aware"],
                        1,
                        y_test,
                        acc,
                        chip_rep,
                        c,
                        primary_stats,
                    )
                    _record_chip_method(
                        "variation_aware_fixed_3",
                        robust_labels["variation_aware_fixed_3"],
                        robust_fixed_k,
                        y_test,
                        acc,
                        chip_rep,
                        c,
                        primary_stats,
                    )

                method_results: dict[str, Any] = {}
                for m in methods:
                    a = acc[m]
                    accuracy_value = a["correct"] / max(a["decisions"], 1)
                    flip_value = a["flip_sum"] / max(a["flip_denom"], 1)
                    mean_reads = a["reads_sum"] / max(a["reads_decisions"], 1)
                    chip_disagreement = float(np.mean(judgment_flip_mask(chip_rep[m].T)))
                    # Chip-level representative labels: majority across decision trials was
                    # already applied per chip; now compute chip-majority accuracy.
                    chip_counts = np.zeros((n, 10), dtype=np.int64)
                    for c in range(chips):
                        chip_counts[row_idx, chip_rep[m][c].astype(np.int64)] += 1
                    chip_majority = voting_decision(chip_counts)
                    res = {
                        "accuracy": float(accuracy_value),
                        "flip_rate": float(flip_value),
                        "mean_reads": float(mean_reads),
                        "accuracy_per_read": float(accuracy_value / mean_reads) if mean_reads > 0 else None,
                        "chip_disagreement_rate": chip_disagreement,
                        "chip_representative_accuracy": float(np.mean(chip_rep[m] == y_test[None, :])),
                        "chip_majority_accuracy": float(accuracy(chip_majority, y_test)),
                        "n_decisions": int(a["decisions"]),
                        "n_images": n,
                        "chips": chips,
                        "decision_trials": trials,
                    }
                    method_results[m] = res
                    metric_records.append(
                        {
                            "condition_id": cid,
                            "mode": mode,
                            "level_pct": level,
                            "adaptive_threshold": adaptive_threshold,
                            "method": m,
                            **{k: v for k, v in res.items() if k not in ("n_images", "chips", "decision_trials")},
                        }
                    )
                    primary_stats[m]["correct_rate"] /= float(trials)
                    primary_stats[m]["flip"] /= float(trials)
                    primary_stats[m]["mean_reads"] /= float(trials)
                    frame = pd.DataFrame(
                        {
                            "condition_id": cid,
                            "mode": mode,
                            "level_pct": level,
                            "method": m,
                            "test_index": test.indices,
                            "true_label": y_test,
                            "correct_rate_trials": primary_stats[m]["correct_rate"],
                            "flip_across_trials": primary_stats[m]["flip"].astype(np.float64),
                            "mean_reads_trials": primary_stats[m]["mean_reads"],
                        }
                    )
                    frame.to_csv(inference_fh, index=False, header=not header_written)
                    header_written = True

                cond_summary = {
                    "condition_id": cid,
                    "mode": mode,
                    "level_pct": level,
                    "adaptive_threshold": adaptive_threshold,
                    "methods": method_results,
                }
                conditions_summary.append(cond_summary)
                print(
                    f"[exp2] {cid}: fixed1 acc={method_results['fixed_1']['accuracy']:.4f} "
                    f"adaptive acc={method_results['adaptive']['accuracy']:.4f} reads={method_results['adaptive']['mean_reads']:.2f} "
                    f"robust acc={method_results['variation_aware']['accuracy']:.4f}",
                    flush=True,
                )

    metrics_df = pd.DataFrame(metric_records)
    metrics_df.to_csv(out_dir / "exp2_metrics.csv", index=False)
    summary = {
        "experiment": "exp2",
        "title": cfg.exp2.name,
        "description": "최종 평가용 MNIST 10,000장에서 5개 가상 칩 × 10회 독립 판정 시행. 같은 읽기 시퀀스에서 고정 다수결, 검증 조정 적응형 다수결, 편차 고려 학습 모델을 비교.",
        "split_used": "test (official MNIST test 10,000)",
        "threshold_source": "validation-only tuning (results/tuning/threshold_tuning.json)",
        "seed": master,
        "chips": chips,
        "decision_trials": trials,
        "max_reads": max_reads,
        "methods": {
            "fixed_1": "같은 칩에서 1회 읽기",
            "fixed_3": "같은 칩에서 3회 읽기, 다수결 (동률: 확률합, 다음 작은 숫자)",
            "fixed_5": "같은 칩에서 5회 읽기, 다수결",
            "adaptive": "검증 데이터에서 조정한 여유 임계값. 평균 확률의 1등-2등 여유가 임계값보다 크면 중단, 아니면 최대 5회까지 추가 읽기 후 다수결",
            "variation_aware": "편차 고려 학습 모델로 1회 읽기",
            "variation_aware_fixed_3": "편차 고려 학습 모델 + 3회 다수결 조합",
        },
        "definitions": {
            "flip_rate": "한 칩에서 같은 이미지에 대한 10회 독립 판정 시행의 최종 라벨이 모두 같지 않은 비율. 시행마다 방법이 요구하는 읽기(1/3/5회 또는 적응형)를 새로 수행한다.",
            "accuracy": "모든 칩 × 시행 × 이미지의 최종 판정 정확도",
            "mean_reads": "판정 1회당 평균 추론 횟수",
            "accuracy_per_read": "accuracy / mean_reads (비율형 참고 지표, 단독 품질 점수가 아님)",
            "chip_disagreement_rate": "칩별 대표 라벨(10회 시행 라벨의 다수결)이 이미지마다 모든 칩에서 같지 않은 비율",
            "adaptive_threshold": "소프트맥스 확률 평균의 1등-2등 여유에 적용한 임계값. 검증 데이터에서 정확도 최고값 - 0.002 이내 후보 중 평균 읽기 최소로 선택",
        },
        "conditions": conditions_summary,
        "files": {
            "metrics_csv": "results/exp2/exp2_metrics.csv",
            "inference_csv_gz": "results/exp2/exp2_inference.csv.gz",
            "figures": [
                "results/figures/exp2_read_accuracy.png",
                "results/figures/exp2_device_accuracy.png",
                "results/figures/exp2_both_accuracy.png",
            ],
        },
        "caveat": "가상 모델 시뮬레이션이다. 편차 고려 학습은 학습 시 읽기 5%, 소자 간 5% 잡음을 사용했으며, 학습 잡음은 미니배치 공통 읽기 잡음으로 근사했다. 최종 평가 데이터는 학습·임계값 조정에 사용하지 않았다.",
    }
    write_json(summary_path, summary)
    save_experiment_config(cfg, out_dir)
    try:
        from .plots import plot_exp2

        plot_exp2(cfg, summary)
    except Exception as exc:
        print(f"[exp2] plotting skipped: {exc}", flush=True)
    return summary
