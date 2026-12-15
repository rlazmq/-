"""Command line interface for the Memristor AI Gauge Lab research engine."""

from __future__ import annotations

import argparse
import time
from typing import Callable

from .blind import run_blind
from .config import load_config
from .data import assert_no_leakage, prepare_splits
from .exp1 import run_exp1
from .exp2 import run_exp2
from .exp3 import run_exp3
from .exp4 import run_exp4
from .export_web import export_web
from .model import train_all
from .reports import generate_report
from .tuning import tune_thresholds


def _step(label: str, fn: Callable, *args, **kwargs):
    print(f"\n=== {label} ===", flush=True)
    started = time.time()
    result = fn(*args, **kwargs)
    print(f"=== {label} done in {time.time() - started:.1f}s ===", flush=True)
    return result


def _figures(cfg) -> None:
    from .common import read_json
    from .config import project_path
    from . import plots

    results_dir = project_path(cfg, "results_dir")
    plot_fns = {
        "exp1": ("exp1/exp1_summary.json", plots.plot_exp1),
        "exp2": ("exp2/exp2_summary.json", plots.plot_exp2),
        "exp3": ("exp3/exp3_summary.json", plots.plot_exp3),
        "exp4": ("exp4/exp4_summary.json", plots.plot_exp4),
    }
    for name, (rel, fn) in plot_fns.items():
        path = results_dir / rel
        if path.exists():
            fn(cfg, read_json(path))
            print(f"[figures] regenerated {name}", flush=True)
        else:
            print(f"[figures] skipped {name} (summary not found)", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m memristor_ai.cli",
        description="Memristor AI Gauge Lab: research simulator and experiments (virtual model, not a physical chip).",
    )
    parser.add_argument("--config", default=None, help="Path to experiment config JSON (default: config/experiment.json)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("prepare-data", "Download MNIST and create deterministic 50k/10k/10k splits"),
        ("train", "Train plain and variation-aware 784-128-10 models"),
        ("tune", "Tune adaptive-majority thresholds on validation data only"),
        ("exp1", "Experiment 1: deviation vs accuracy and reproducibility (test set)"),
        ("exp2", "Experiment 2: fixed/adaptive majority vs variation-aware training"),
        ("exp3", "Experiment 3: AI-chip Gauge R&R health check (validation 30 images)"),
        ("exp4", "Experiment 4: 3-sigma re-read rule comparison"),
        ("blind", "Blind diagnostic sets: analysis-only file, answer key, automated check"),
        ("figures", "Regenerate all paper figures from saved summaries"),
        ("export-web", "Export Python results, models and parity fixtures to web/public/data"),
        ("report", "Generate results/SUMMARY_REPORT.md"),
        ("all", "Run the complete pipeline in dependency order"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--force", action="store_true", help="Ignore cached outputs and recompute")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    cmd = args.command
    force = bool(getattr(args, "force", False))

    if cmd == "prepare-data":
        splits = _step("prepare-data", prepare_splits, cfg, force=force)
        assert_no_leakage(splits)
        print(f"train={len(splits.train)} validation={len(splits.validation)} test={len(splits.test)}")
    elif cmd == "train":
        summary = _step("train", train_all, cfg, force=force)
        print(
            f"plain best val clean memristor={summary['plain']['best_clean_memristor_val_accuracy']:.4f} | "
            f"variation-aware={summary['variation_aware']['best_clean_memristor_val_accuracy']:.4f}"
        )
    elif cmd == "tune":
        _step("tune", tune_thresholds, cfg, force=force)
    elif cmd == "exp1":
        _step("exp1", run_exp1, cfg, force=force)
    elif cmd == "exp2":
        _step("exp2", run_exp2, cfg, force=force)
    elif cmd == "exp3":
        _step("exp3", run_exp3, cfg, force=force)
    elif cmd == "exp4":
        _step("exp4", run_exp4, cfg, force=force)
    elif cmd == "blind":
        _step("blind", run_blind, cfg, force=force)
    elif cmd == "figures":
        _step("figures", _figures, cfg)
    elif cmd == "export-web":
        _step("export-web", export_web, cfg)
    elif cmd == "report":
        _step("report", generate_report, cfg)
    elif cmd == "all":
        splits = _step("prepare-data", prepare_splits, cfg, force=force)
        assert_no_leakage(splits)
        _step("train", train_all, cfg, force=force)
        _step("tune", tune_thresholds, cfg, force=force)
        # Tuning uses validation only. Run Exp2 before Exp3 only so web export can link evidence;
        # Exp3 itself uses validation only. Exp4 depends on Exp3 sigma estimates.
        _step("exp2", run_exp2, cfg, force=force)
        _step("exp3", run_exp3, cfg, force=force)
        _step("exp4", run_exp4, cfg, force=force)
        _step("exp1", run_exp1, cfg, force=force)
        _step("blind", run_blind, cfg, force=force)
        _step("export-web", export_web, cfg)
        _step("report", generate_report, cfg)
    else:  # pragma: no cover
        raise ValueError(f"Unknown command {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
