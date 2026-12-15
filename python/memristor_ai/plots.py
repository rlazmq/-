"""Paper-ready figures generated from Python experiment results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import Config, ensure_dir, project_path
from .metrics import accuracy  # noqa: F401  (kept for interactive notebook use)

MODE_COLORS = {"read": "#2563EB", "device": "#D97706", "both": "#0F766E"}
MODE_LABELS = {"read": "Read only", "device": "Device only", "both": "Both"}
METHOD_COLORS = {
    "fixed_1": "#64748B",
    "fixed_3": "#2563EB",
    "fixed_5": "#1D4ED8",
    "adaptive": "#0F766E",
    "variation_aware": "#D97706",
    "variation_aware_fixed_3": "#B45309",
    "adaptive_tuned": "#0F766E",
    "three_sigma": "#E11D48",
}
METHOD_LABELS = {
    "fixed_1": "Fixed 1",
    "fixed_3": "Fixed 3",
    "fixed_5": "Fixed 5",
    "adaptive": "Adaptive (val-tuned)",
    "variation_aware": "Variation-aware",
    "variation_aware_fixed_3": "Var-aware + fixed 3",
    "adaptive_tuned": "Adaptive (val-tuned)",
    "three_sigma": "3σ rule",
}
METHOD_MARKERS = {
    "fixed_1": "o",
    "fixed_3": "s",
    "fixed_5": "^",
    "adaptive": "D",
    "variation_aware": "P",
    "variation_aware_fixed_3": "X",
    "adaptive_tuned": "D",
    "three_sigma": "*",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _fig_dir(cfg: Config) -> Path:
    return ensure_dir(project_path(cfg, "results_dir") / "figures")


def _save(fig: plt.Figure, cfg: Config, name: str) -> None:
    path = _fig_dir(cfg) / name
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _level_axis(ax: plt.Axes, levels: list[Any]) -> None:
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"{int(l)}%" if float(l).is_integer() else f"{l}%" for l in levels])


def plot_exp1(cfg: Config, summary: dict[str, Any]) -> None:
    _style()
    conds = summary["conditions"]
    levels = sorted({c["level_pct"] for c in conds})

    # Accuracy vs deviation.
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for mode in ("read", "device", "both"):
        rows = sorted([c for c in conds if c["mode"] == mode], key=lambda c: levels.index(c["level_pct"]))
        ax.plot(
            range(len(levels)),
            [c["accuracy_read_mean"] * 100 for c in rows],
            marker="o",
            color=MODE_COLORS[mode],
            label=f"{MODE_LABELS[mode]} (mean of 10 reads)",
            linewidth=2,
            markersize=5,
        )
    _level_axis(ax, levels)
    ax.set_xlabel("Relative standard deviation")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Exp 1 · Accuracy vs deviation (MNIST test, N=10,000)")
    ax.legend(loc="lower left")
    _save(fig, cfg, "exp1_accuracy_vs_deviation.png")

    # Flip vs chip disagreement.
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    for ax, key, title in (
        (axes[0], "flip_rate", "Repeat flip rate (same chip, 10 reads)"),
        (axes[1], "chip_disagreement_rate", "Chip disagreement (10 chips, 1 read each)"),
    ):
        for mode in ("read", "device", "both"):
            rows = sorted([c for c in conds if c["mode"] == mode], key=lambda c: levels.index(c["level_pct"]))
            ax.plot(
                range(len(levels)),
                [c[key] * 100 for c in rows],
                marker="o",
                color=MODE_COLORS[mode],
                label=MODE_LABELS[mode],
                linewidth=2,
                markersize=5,
            )
        _level_axis(ax, levels)
        ax.set_xlabel("Relative standard deviation")
        ax.set_ylabel("Images with disagreement (%)")
        ax.set_title(title)
        ax.set_ylim(-2, 102)
        ax.legend(loc="upper left")
    fig.suptitle("Exp 1 · Judgment inconsistency vs deviation", y=1.02, fontsize=12)
    fig.tight_layout()
    _save(fig, cfg, "exp1_flip_chip_disagreement_vs_deviation.png")


def plot_exp2(cfg: Config, summary: dict[str, Any]) -> None:
    _style()
    methods = ["fixed_1", "fixed_3", "fixed_5", "adaptive", "variation_aware", "variation_aware_fixed_3"]
    for mode in ("read", "device", "both"):
        rows = [c for c in summary["conditions"] if c["mode"] == mode]
        levels = sorted({c["level_pct"] for c in rows})
        fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.0))
        panels = [
            ("accuracy", "Accuracy", 100.0, "Accuracy (%)"),
            ("flip_rate", "Flip rate across 10 decision trials", 100.0, "Flip rate (%)"),
            ("mean_reads", "Mean reads per decision", 1.0, "Reads"),
        ]
        for ax, (metric, title, scale, ylabel) in zip(axes, panels):
            for method in methods:
                ys = []
                for level in levels:
                    cond = next(c for c in rows if c["level_pct"] == level)
                    ys.append(cond["methods"][method][metric] * scale)
                ax.plot(
                    range(len(levels)),
                    ys,
                    marker=METHOD_MARKERS[method],
                    color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method],
                    linewidth=1.8,
                    markersize=5,
                )
            _level_axis(ax, levels)
            ax.set_title(title)
            ax.set_xlabel("Relative standard deviation")
            ax.set_ylabel(ylabel)
            if metric == "flip_rate":
                ax.set_ylim(-2, 102)
            if metric == "mean_reads":
                ax.set_ylim(0.8, 5.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
        fig.suptitle(f"Exp 2 · Solution comparison — {MODE_LABELS[mode]} (5 chips × 10 trials × 10,000 images)", y=1.01, fontsize=12)
        fig.tight_layout()
        _save(fig, cfg, f"exp2_{mode}_accuracy.png")


def plot_exp3(cfg: Config, summary: dict[str, Any]) -> None:
    _style()
    conds = summary["conditions"]
    cond_values = list(conds.values()) if isinstance(conds, dict) else list(conds)
    levels = sorted({c["level_pct"] for c in cond_values if c["mode"] == "read"})
    comp_keys = ["image", "chip", "interaction", "repeat"]
    comp_labels = {"image": "Image (part)", "chip": "Chip (between)", "interaction": "Image × chip", "repeat": "Repeat reads"}
    comp_colors = {"image": "#94A3B8", "chip": "#D97706", "interaction": "#F59E0B", "repeat": "#2563EB"}

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 8.6), sharex=True)
    for ax, mode in zip(axes, ("read", "device", "both")):
        rows = sorted([c for c in cond_values if c["mode"] == mode], key=lambda c: levels.index(c["level_pct"]))
        bottom = np.zeros(len(levels))
        x = np.arange(len(levels))
        for key in comp_keys:
            vals = np.array([c["percent_contribution"][key] for c in rows])
            ax.bar(x, vals, bottom=bottom, color=comp_colors[key], width=0.62, label=comp_labels[key])
            bottom += vals
        _level_axis(ax, levels)
        ax.set_ylabel("Share of total variance (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"{MODE_LABELS[mode]} deviation")
        ax.grid(axis="x", visible=False)
    axes[-1].set_xlabel("Relative standard deviation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Exp 3 · Variance components — AI-chip Gauge R&R application (30 images × 10 chips × 5 reads)", y=0.995, fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    _save(fig, cfg, "exp3_variance_components.png")

    fig, axes = plt.subplots(3, 2, figsize=(11.0, 9.0), sharex=True)
    for r, mode in enumerate(("read", "device", "both")):
        rows = sorted([c for c in cond_values if c["mode"] == mode], key=lambda c: levels.index(c["level_pct"]))
        x = np.arange(len(levels))
        ax = axes[r, 0]
        ax.plot(x, [c["judgment_metrics"]["flip_rate_within_chip"] * 100 for c in rows], marker="o", color="#2563EB", label="Within-chip flip")
        ax.plot(x, [c["judgment_metrics"]["chip_disagreement_rate_chip_majority"] * 100 for c in rows], marker="s", color="#D97706", label="Chip disagreement")
        ax.set_ylabel("Percent of images (%)")
        ax.set_ylim(-2, 102)
        ax.set_title(f"{MODE_LABELS[mode]} · judgment inconsistency")
        if r == 0:
            ax.legend(loc="upper left", fontsize=8)
        _level_axis(ax, levels)
        ax2 = axes[r, 1]
        within = [c["kappa"]["within_chip"]["mean_fleiss_kappa"] for c in rows]
        between = [c["kappa"]["between_chip"]["fleiss_kappa"]["kappa"] for c in rows]
        truth = [c["kappa"]["against_truth"]["mean_cohen_kappa"] for c in rows]
        ax2.plot(x, [np.nan if v is None else v for v in within], marker="o", color="#2563EB", label="Within-chip Fleiss")
        ax2.plot(x, [np.nan if v is None else v for v in between], marker="s", color="#0F766E", label="Between-chip Fleiss")
        ax2.plot(x, [np.nan if v is None else v for v in truth], marker="^", color="#D97706", label="Chip-majority vs truth (Cohen, mean)")
        ax2.set_ylim(-0.1, 1.05)
        ax2.set_ylabel("Kappa")
        ax2.set_title(f"{MODE_LABELS[mode]} · agreement")
        if r == 0:
            ax2.legend(loc="lower left", fontsize=8)
        _level_axis(ax2, levels)
    for ax in axes[-1, :]:
        ax.set_xlabel("Relative standard deviation")
    fig.suptitle("Exp 3 · Judgment flip, chip disagreement and kappa", y=0.995, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _save(fig, cfg, "exp3_flip_kappa_vs_deviation.png")


def plot_exp4(cfg: Config, summary: dict[str, Any]) -> None:
    _style()
    methods = ["fixed_1", "fixed_3", "fixed_5", "adaptive_tuned", "three_sigma"]
    conds = summary["conditions"]
    cond_values = list(conds.values()) if isinstance(conds, dict) else list(conds)
    levels = sorted({c["level_pct"] for c in cond_values if c["mode"] == "read"})

    # Accuracy vs mean reads at 5% and 10% for read and both conditions.
    for mode in ("read", "both"):
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=False)
        for ax, level in zip(axes, (5, 10)):
            cond = next((c for c in conds if c["mode"] == mode and c["level_pct"] == level), None)
            if cond is None:
                ax.axis("off")
                continue
            for method in methods:
                r = cond["methods"][method]
                ax.scatter(
                    r["mean_reads"],
                    r["accuracy"] * 100,
                    s=90,
                    color=METHOD_COLORS[method],
                    marker=METHOD_MARKERS[method],
                    label=METHOD_LABELS[method],
                    zorder=3,
                )
            ax.set_title(f"{MODE_LABELS[mode]} {level}% · σ={cond['sigma_repeat_from_exp3']:.3f}, 3σ={cond['three_sigma_threshold']:.3f}")
            ax.set_xlabel("Mean reads per decision")
            ax.set_ylabel("Accuracy (%)")
            ax.set_xlim(0.7, 5.3)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, loc="lower right", fontsize=7.5)
        fig.suptitle(f"Exp 4 · Accuracy vs read cost — {MODE_LABELS[mode]}", y=1.02, fontsize=12)
        fig.tight_layout()
        _save(fig, cfg, f"exp4_accuracy_vs_reads_{mode}.png")

    # Full 3x3 grid across modes and metrics.
    fig, axes = plt.subplots(3, 3, figsize=(14.2, 9.4), sharex=True)
    for r, mode in enumerate(("read", "device", "both")):
        rows = sorted([c for c in conds if c["mode"] == mode], key=lambda c: levels.index(c["level_pct"]))
        x = np.arange(len(levels))
        panels = [
            ("accuracy", 100.0, "Accuracy (%)"),
            ("flip_rate", 100.0, "Flip rate (%)"),
            ("mean_reads", 1.0, "Mean reads"),
        ]
        for cidx, (metric, scale, ylabel) in enumerate(panels):
            ax = axes[r, cidx]
            for method in methods:
                ax.plot(
                    x,
                    [c["methods"][method][metric] * scale for c in rows],
                    marker=METHOD_MARKERS[method],
                    color=METHOD_COLORS[method],
                    label=METHOD_LABELS[method],
                    linewidth=1.7,
                    markersize=4.5,
                )
            _level_axis(ax, levels)
            ax.set_title(f"{MODE_LABELS[mode]} · {ylabel}")
            ax.set_ylabel(ylabel)
            if metric == "flip_rate":
                ax.set_ylim(-2, 102)
            if metric == "mean_reads":
                ax.set_ylim(0.8, 5.2)
            if r == 2:
                ax.set_xlabel("Relative standard deviation")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Exp 4 · 3σ re-read rule vs fixed majority and validation-tuned threshold", y=0.995, fontsize=12)
    fig.tight_layout(rect=(0, 0.035, 1, 0.975))
    _save(fig, cfg, "exp4_methods_by_condition.png")
