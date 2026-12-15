"""Experiment 4: 3-sigma re-read rule vs fixed and validation-tuned thresholds."""

from __future__ import annotations

import gzip
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    condition_id,
    experiment_dir,
    load_baseline_network,
    read_json,
    save_experiment_config,
    simulate_stopping_rule,
    write_json,
)
from .config import Config, deviation_std, project_path
from .data import get_split
from .memristor import ChipReadModel, create_chip
from .metrics import judgment_flip_mask, voting_decision
from .rng import spawn_rng
from .tuning import load_tuning, threshold_for

EXP4_METHODS = ["fixed_1", "fixed_3", "fixed_5", "adaptive_tuned", "three_sigma"]


def _load_exp3_summary(cfg: Config) -> dict[str, Any]:
    path = project_path(cfg, "results_dir") / "exp3" / "exp3_summary.json"
    if not path.exists():
        raise FileNotFoundError("exp3_summary.json not found. Run experiment 3 before experiment 4.")
    return read_json(path)


def run_exp4(cfg: Config, force: bool = False) -> dict[str, Any]:
    out_dir = experiment_dir(cfg, "exp4")
    summary_path = out_dir / "exp4_summary.json"
    if summary_path.exists() and not force:
        return read_json(summary_path)

    master = int(cfg.seed)
    test = get_split(cfg, "test")
    x_test = test.x()
    y_test = test.y
    n = len(y_test)
    trials = int(cfg.exp4.decision_trials)
    max_reads = int(cfg.exp4.max_reads)
    sigma_multiplier = float(cfg.exp4.sigma_multiplier)
    tuning = load_tuning(cfg)
    exp3 = _load_exp3_summary(cfg)
    network = load_baseline_network(cfg)
    methods = list(cfg.exp4.methods)
    row_idx = np.arange(n)

    metric_records: list[dict[str, Any]] = []
    conditions_summary: list[dict[str, Any]] = []
    inference_path = out_dir / "exp4_inference.csv.gz"
    header_written = False
    with gzip.open(inference_path, "wt", encoding="utf-8", newline="") as inference_fh:
        for mode in cfg.exp4.modes:
            for level in cfg.exp4.levels_pct:
                cid = condition_id(mode, level)
                read_std, device_std = deviation_std(level, mode)
                if cid not in exp3["conditions"]:
                    raise KeyError(f"Missing exp3 condition {cid}; run exp3 for all configured modes/levels first")
                sigma_repeat = float(exp3["conditions"][cid]["sigma"]["repeat"])
                three_sigma_threshold = sigma_multiplier * sigma_repeat
                tuned_threshold = threshold_for(tuning, mode, level)

                chip = create_chip(
                    network,
                    device_std,
                    rng=spawn_rng(master, "exp4", mode, level, "primary_chip"),
                    label=f"exp4-{cid}-chip",
                )
                rm = ChipReadModel(network, chip, x_test, read_std)
                read_rng = spawn_rng(master, "exp4", mode, level, "reads")

                labels = {m: np.empty((trials, n), dtype=np.int8) for m in methods}
                reads = {
                    m: np.empty((trials, n), dtype=np.int16)
                    for m in ("adaptive_tuned", "three_sigma")
                }
                for t in range(trials):
                    probs_seq = np.empty((max_reads, n, 10), dtype=np.float64)
                    for r in range(max_reads):
                        probs_seq[r] = rm.read_probs(read_rng)
                    preds_seq = np.argmax(probs_seq, axis=2)  # (K, N)
                    labels["fixed_1"][t] = preds_seq[0]
                    reads["adaptive_tuned"][t] = 1  # overwritten below
                    reads["three_sigma"][t] = 1  # overwritten below
                    for k, m in ((3, "fixed_3"), (5, "fixed_5")):
                        counts = np.zeros((n, 10), dtype=np.int64)
                        for r in range(k):
                            counts[row_idx, preds_seq[r]] += 1
                        labels[m][t] = voting_decision(counts, np.sum(probs_seq[:k], axis=0))
                    lab_a, used_a = simulate_stopping_rule(probs_seq, tuned_threshold, max_reads=max_reads)
                    lab_s, used_s = simulate_stopping_rule(probs_seq, three_sigma_threshold, max_reads=max_reads)
                    labels["adaptive_tuned"][t] = lab_a
                    reads["adaptive_tuned"][t] = used_a
                    labels["three_sigma"][t] = lab_s
                    reads["three_sigma"][t] = used_s

                method_results: dict[str, Any] = {}
                for m in methods:
                    lab = labels[m].astype(np.int64)
                    if m in reads:
                        used = reads[m].astype(np.float64)
                    else:
                        k = {"fixed_1": 1, "fixed_3": 3, "fixed_5": 5}[m]
                        used = np.full((trials, n), float(k), dtype=np.float64)
                    correct = lab == y_test[None, :]
                    acc_value = float(np.mean(correct))
                    flip_mask = np.any(lab != lab[:1, :], axis=0)
                    flip_value = float(np.mean(flip_mask))
                    mean_reads = float(np.mean(used))
                    res = {
                        "accuracy": acc_value,
                        "flip_rate": flip_value,
                        "mean_reads": mean_reads,
                        "mean_extra_reads": float(mean_reads - 1.0),
                        "accuracy_per_read": float(acc_value / mean_reads) if mean_reads > 0 else None,
                        "overread_rate": float(np.mean(used > 1.0)),
                        "max_reads_share": float(np.mean(used >= max_reads)),
                        "mean_reads_on_correct": float(np.mean(used[correct])) if np.any(correct) else None,
                        "mean_reads_on_incorrect": float(np.mean(used[~correct])) if np.any(~correct) else None,
                        "n_decisions": int(lab.size),
                    }
                    method_results[m] = res
                    metric_records.append(
                        {
                            "condition_id": cid,
                            "mode": mode,
                            "level_pct": level,
                            "tuned_threshold": tuned_threshold,
                            "sigma_repeat": sigma_repeat,
                            "three_sigma_threshold": three_sigma_threshold,
                            "method": m,
                            **res,
                        }
                    )
                    per_image_correct = np.mean(correct, axis=0)
                    per_image_flip = flip_mask.astype(np.float64)
                    per_image_reads = np.mean(used, axis=0)
                    frame = pd.DataFrame(
                        {
                            "condition_id": cid,
                            "mode": mode,
                            "level_pct": level,
                            "method": m,
                            "test_index": test.indices,
                            "true_label": y_test,
                            "correct_rate_trials": per_image_correct,
                            "flip_across_trials": per_image_flip,
                            "mean_reads_trials": per_image_reads,
                        }
                    )
                    frame.to_csv(inference_fh, index=False, header=not header_written)
                    header_written = True

                base = method_results["fixed_1"]
                for m in methods:
                    r = method_results[m]
                    r["accuracy_gain_vs_fixed1_pp"] = (r["accuracy"] - base["accuracy"]) * 100.0
                    r["flip_reduction_vs_fixed1_pp"] = (base["flip_rate"] - r["flip_rate"]) * 100.0
                condition_entry = {
                    "condition_id": cid,
                    "mode": mode,
                    "level_pct": level,
                    "read_sd_pct": round(read_std * 100, 3),
                    "device_sd_pct": round(device_std * 100, 3),
                    "sigma_repeat_from_exp3": sigma_repeat,
                    "sigma_multiplier": sigma_multiplier,
                    "three_sigma_threshold": three_sigma_threshold,
                    "validation_tuned_threshold": tuned_threshold,
                    "chip": {"device_clipped_cells": int(chip.clipped_cells), "total_cells": int(chip.total_cells)},
                    "expected_read_clipped_cells_per_read": float(rm.expected_read_clipped_cells),
                    "methods": method_results,
                }
                conditions_summary.append(condition_entry)
                ts = method_results["three_sigma"]
                ad = method_results["adaptive_tuned"]
                print(
                    f"[exp4] {cid}: sigma={sigma_repeat:.4f} 3sigma={three_sigma_threshold:.4f} "
                    f"3s_acc={ts['accuracy']:.4f} reads={ts['mean_reads']:.2f} | "
                    f"tuned_acc={ad['accuracy']:.4f} reads={ad['mean_reads']:.2f}",
                    flush=True,
                )

    pd.DataFrame(metric_records).to_csv(out_dir / "exp4_metrics.csv", index=False)
    summary = {
        "experiment": "exp4",
        "title": cfg.exp4.name,
        "description": "최종 평가용 MNIST 10,000장. 기준 칩 1개에서 편차 조건마다 10회 독립 판정 시행. 실험 3의 같은 조건 반복성 표준편차 σ를 사용한 3σ 규칙을 고정 다수결, 검증 조정 적응형 기준과 비교.",
        "split_used": "test (official MNIST test 10,000)",
        "sigma_source": "results/exp3/exp3_summary.json repeatability standard deviation for the same mode and deviation level",
        "adaptive_threshold_source": "results/tuning/threshold_tuning.json (validation only)",
        "test_used_for_tuning": False,
        "seed": master,
        "sigma_multiplier": sigma_multiplier,
        "max_reads": max_reads,
        "decision_trials": trials,
        "stopping_rule": cfg.exp4.stop_rule,
        "definitions": {
            "margin": "소프트맥스 확률의 1등-2등 차이. 재판정 중에는 지금까지 읽은 확률의 평균에서 계산",
            "three_sigma_rule": "평균 확률의 판정 여유가 3σ보다 크면 즉시 종료, 3σ 이하이면 최대 5회까지 추가 읽기. 최종 판정은 사용한 모든 읽기의 다수결",
            "adaptive_tuned": "검증 데이터에서 조정한 임계값을 같은 방식으로 적용",
            "fixed_k": "항상 k회 읽고 다수결 (동률: 확률합, 다음 작은 숫자)",
            "flip_rate": "같은 이미지에 대한 10회 독립 판정 시행의 최종 라벨이 모두 같지 않은 비율",
            "accuracy_per_read": "accuracy / mean_reads (비율형 참고 지표. 정확도만 높고 읽기가 많은 방법을 자동으로 우수하다고 판정하지 않는다)",
        },
        "conditions": conditions_summary,
        "limitations": [
            "3σ 임계값은 반복성(같은 칩, 같은 사진, 새 읽기)에서만 나온다. 칩 간 고정 편차와 사진×칩 상호작용은 보정하지 않는다.",
            "소자 간 편차만 있는 조건(read noise 0%)에서는 σ_repeat=0이므로 3σ=0이 되고, 판정 여유가 0보다 크면 첫 읽기에서 항상 종료한다. 이 조건에서 재판정은 읽기 잡음을 줄이지 못한다.",
            "3σ 규칙이 정확도를 보장하지는 않는다. 다수결은 여러 번의 새로운 읽기 잡음을 줄일 수 있지만, 칩에 고정된 편향이나 체계적 오분류는 줄이지 못할 수 있다.",
            "판정 여유는 소프트맥스 확률 기반이며 보정된 확률(calibrated probability)이나 통계적 신뢰구간이 아니다. 온도 스케일링 등 확률 보정을 하지 않았다.",
            "σ는 실험 3의 30장 이미지·10개 칩 추정값이므로 표본 변동이 있다. 다른 이미지 집합이나 칩 세트에서는 σ를 다시 추정해야 한다.",
            "3σ 규칙은 기준 칩 1개에서 평가했다. 여러 칩에 걸친 칩 간 변동은 실험 3과 실험 2에서 별도로 다룬다.",
            "최대 재판정 횟수는 5회로 제한했다. 최대 횟수를 늘리면 읽기 비용이 증가하고, 상관된 칩 오차에는 도움이 되지 않을 수 있다.",
        ],
        "files": {
            "metrics_csv": "results/exp4/exp4_metrics.csv",
            "inference_csv_gz": "results/exp4/exp4_inference.csv.gz",
            "figures": [
                "results/figures/exp4_accuracy_vs_reads_read.png",
                "results/figures/exp4_accuracy_vs_reads_both.png",
                "results/figures/exp4_methods_by_condition.png",
            ],
        },
        "caveat": "가상 모델 시뮬레이션이다. 3σ 규칙의 효율은 편차 종류와 크기에 따라 달라지며, 위 한계를 함께 보고해야 한다.",
    }
    write_json(summary_path, summary)
    save_experiment_config(cfg, out_dir)
    try:
        from .plots import plot_exp4

        plot_exp4(cfg, summary)
    except Exception as exc:
        print(f"[exp4] plotting skipped: {exc}", flush=True)
    return summary
