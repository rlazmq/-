"""Validation-only tuning of the adaptive majority margin threshold."""

from __future__ import annotations

from typing import Any

import numpy as np

from .common import (
    condition_id,
    experiment_dir,
    load_baseline_network,
    read_json,
    save_experiment_config,
    simulate_stopping_rule,
    to_json_safe,
    write_json,
)
from .config import Config, deviation_std, project_path
from .data import get_split, validation_subset_indices
from .memristor import ChipReadModel, create_chip
from .metrics import accuracy
from .rng import spawn_rng


def tune_thresholds(cfg: Config, force: bool = False) -> dict[str, Any]:
    out_dir = experiment_dir(cfg, "tuning")
    out_path = out_dir / "threshold_tuning.json"
    if out_path.exists() and not force:
        cached = read_json(out_path)
        if cached.get("tuning_seed") == int(cfg.seed) and cached.get("conditions"):
            return cached

    master = int(cfg.seed)
    validation = get_split(cfg, "validation")
    limit = int(cfg.threshold_tuning.validation_image_limit)
    subset = validation_subset_indices(cfg, limit)
    x_val = validation.x()[subset]
    y_val = validation.y[subset]
    k_reads = int(cfg.threshold_tuning.reads_per_image)
    candidates = [float(t) for t in cfg.threshold_tuning.candidate_margin_thresholds]
    slack = float(cfg.threshold_tuning.accuracy_slack)

    network = load_baseline_network(cfg)
    conditions: dict[str, Any] = {}
    for mode in cfg.exp2.modes:
        for level in cfg.exp2.levels_pct:
            read_std, device_std = deviation_std(level, mode)
            cid = condition_id(mode, level)
            chip = create_chip(
                network,
                device_std,
                rng=spawn_rng(master, "tuning", mode, level, "primary_chip"),
                label=f"tuning-{cid}",
            )
            read_model = ChipReadModel(network, chip, x_val, read_std)
            read_rng = spawn_rng(master, "tuning", mode, level, "reads")
            probs_reads = np.empty((k_reads, len(y_val), 10), dtype=np.float64)
            for r in range(k_reads):
                probs_reads[r] = read_model.read_probs(read_rng)

            rows: list[dict[str, Any]] = []
            for threshold in candidates:
                labels, used = simulate_stopping_rule(probs_reads, threshold, max_reads=k_reads)
                rows.append(
                    {
                        "threshold": threshold,
                        "validation_accuracy": accuracy(labels, y_val),
                        "mean_reads": float(np.mean(used)),
                        "overread_rate": float(np.mean(used > 1)),
                    }
                )
            best_acc = max(row["validation_accuracy"] for row in rows)
            eligible = [row for row in rows if row["validation_accuracy"] >= best_acc - slack - 1e-12]
            chosen = min(eligible, key=lambda row: (row["mean_reads"], row["threshold"]))
            conditions[cid] = {
                "mode": mode,
                "level_pct": level,
                "selected_threshold": float(chosen["threshold"]),
                "validation_accuracy": float(chosen["validation_accuracy"]),
                "validation_mean_reads": float(chosen["mean_reads"]),
                "best_candidate_accuracy": float(best_acc),
                "validation_image_count": int(len(y_val)),
                "candidates": rows,
            }
            print(
                f"[tuning] {cid}: threshold={chosen['threshold']:.2f} "
                f"val_acc={chosen['validation_accuracy']:.4f} reads={chosen['mean_reads']:.3f}",
                flush=True,
            )

    payload = {
        "tuning_seed": master,
        "split_used": "validation",
        "validation_image_limit": limit,
        "reads_per_image": k_reads,
        "accuracy_slack": slack,
        "selection_rule": cfg.threshold_tuning.selection_rule,
        "test_data_used": False,
        "conditions": conditions,
    }
    write_json(out_path, payload)
    save_experiment_config(cfg, out_dir)
    return payload


def load_tuning(cfg: Config) -> dict[str, Any]:
    path = project_path(cfg, "results_dir") / "tuning" / "threshold_tuning.json"
    if not path.exists():
        raise FileNotFoundError("Threshold tuning results not found. Run `python -m memristor_ai.cli tune`.")
    return read_json(path)


def threshold_for(tuning: dict[str, Any], mode: str, level_pct: float) -> float:
    return float(tuning["conditions"][condition_id(mode, level_pct)]["selected_threshold"])
