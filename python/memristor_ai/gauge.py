"""AI-chip Gauge R&R style analysis and kappa summaries.

This is an application of measurement-system analysis to AI chip judgments,
not a copy of a manufacturing Gauge R&R report. Parts = images, appraisers =
chips, trials = repeated reads. The response is the top-1 minus top-2 softmax
probability margin for each read.

Model (balanced two-way random effects with interaction):
    y_ijk = mu + image_i + chip_j + (image x chip)_ij + error_ijk
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .kappa import (
    KAPPA_LIMITATIONS,
    cohen_kappa,
    fleiss_kappa,
    mean_pairwise_cohen,
)
from .metrics import accuracy, flip_rate, judgment_flip_mask, pooled_within_sd, voting_decision


def _fmt(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    v = float(value)
    if not np.isfinite(v):
        return None
    return round(v, digits)


def anova_from_tidy(df: pd.DataFrame) -> dict[str, Any]:
    """Closed-form balanced two-way ANOVA SS/df/MS for image x chip with repeats."""

    required = {"image_id", "chip_id", "repeat", "margin"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")
    d = df.copy()
    n_images = int(d["image_id"].nunique())
    n_chips = int(d["chip_id"].nunique())
    counts = d.groupby(["image_id", "chip_id"]).size()
    if counts.nunique() != 1:
        raise ValueError("Gauge design must be balanced (same number of repeats for every image x chip cell)")
    n_repeats = int(counts.iloc[0])
    if len(d) != n_images * n_chips * n_repeats:
        raise ValueError("Gauge design has missing cells")
    if n_images < 2 or n_chips < 2 or n_repeats < 2:
        raise ValueError("Need at least 2 images, 2 chips and 2 repeats")

    y = d["margin"].to_numpy(dtype=np.float64)
    grand = float(np.mean(y))
    image_means = d.groupby("image_id")["margin"].mean().sort_index()
    chip_means = d.groupby("chip_id")["margin"].mean().sort_index()
    cell_means = d.groupby(["image_id", "chip_id"])["margin"].mean().sort_index()

    ss_total = float(np.sum((y - grand) ** 2))
    ss_image = float(n_chips * n_repeats * np.sum((image_means.to_numpy() - grand) ** 2))
    ss_chip = float(n_images * n_repeats * np.sum((chip_means.to_numpy() - grand) ** 2))
    ss_cells = float(n_repeats * np.sum((cell_means.to_numpy() - grand) ** 2))
    ss_interaction = float(ss_cells - ss_image - ss_chip)
    ss_error = float(ss_total - ss_cells)
    # Remove floating-point cancellation dust for identical repeated reads
    # (e.g. device-only noise, where repeat error variance is mathematically zero).
    _ss_tol = 1e-12 * max(1.0, abs(ss_total))
    if abs(ss_error) < _ss_tol:
        ss_error = 0.0
    if abs(ss_interaction) < _ss_tol:
        ss_interaction = 0.0

    df_image = n_images - 1
    df_chip = n_chips - 1
    df_interaction = (n_images - 1) * (n_chips - 1)
    df_error = n_images * n_chips * (n_repeats - 1)
    df_total = n_images * n_chips * n_repeats - 1

    def term(ss: float, df: int) -> dict[str, Any]:
        return {"ss": float(ss), "df": int(df), "ms": float(ss / df)}

    terms = {
        "image": term(ss_image, df_image),
        "chip": term(ss_chip, df_chip),
        "interaction": term(ss_interaction, df_interaction),
        "repeat_error": term(ss_error, df_error),
        "total": term(ss_total, df_total),
    }
    ms = {k: v["ms"] for k, v in terms.items()}
    sigma2_raw = {
        "repeat": ms["repeat_error"],
        "interaction": (ms["interaction"] - ms["repeat_error"]) / n_repeats,
        "chip": (ms["chip"] - ms["interaction"]) / (n_images * n_repeats),
        "image": (ms["image"] - ms["interaction"]) / (n_chips * n_repeats),
    }
    for key in ("chip", "interaction"):
        terms[key]["f"] = float(ms[key] / ms["repeat_error"]) if ms["repeat_error"] > 0 else None
    terms["image"]["f"] = float(ms["image"] / ms["interaction"]) if ms["interaction"] > 0 else None

    sigma2 = {k: max(0.0, float(v)) for k, v in sigma2_raw.items()}
    negative_raw = [k for k, v in sigma2_raw.items() if v < -1e-12]
    gauge_var = sigma2["chip"] + sigma2["interaction"] + sigma2["repeat"]
    total_var = sigma2["image"] + gauge_var
    if total_var > 0:
        pct = {k: 100.0 * sigma2[k] / total_var for k in ("image", "chip", "interaction", "repeat")}
        pct["gauge"] = 100.0 * gauge_var / total_var
        study_pct = 100.0 * np.sqrt(gauge_var / total_var)
    else:
        pct = {k: 0.0 for k in ("image", "chip", "interaction", "repeat", "gauge")}
        study_pct = 0.0
    if gauge_var > 0:
        gauge_shares = {
            "repeat": sigma2["repeat"] / gauge_var,
            "chip": sigma2["chip"] / gauge_var,
            "interaction": sigma2["interaction"] / gauge_var,
            "chip_related": (sigma2["chip"] + sigma2["interaction"]) / gauge_var,
        }
        capability_snr = float(np.sqrt(sigma2["image"] / gauge_var))
        ndc = float(np.floor(1.41 * np.sqrt(sigma2["image"] / gauge_var))) if sigma2["image"] >= 0 else None
    else:
        gauge_shares = {"repeat": 0.0, "chip": 0.0, "interaction": 0.0, "chip_related": 0.0}
        capability_snr = None
        ndc = None

    return {
        "design": {"n_images": n_images, "n_chips": n_chips, "n_repeats": n_repeats, "n_observations": int(len(d))},
        "grand_mean_margin": float(grand),
        "anova": terms,
        "sigma2_raw": sigma2_raw,
        "sigma2": sigma2,
        "negative_raw_estimates": negative_raw,
        "variance_components": {
            "image": sigma2["image"],
            "chip": sigma2["chip"],
            "interaction": sigma2["interaction"],
            "repeat": sigma2["repeat"],
            "gauge": gauge_var,
            "total": total_var,
        },
        "sigma": {
            "image": float(np.sqrt(sigma2["image"])),
            "chip": float(np.sqrt(sigma2["chip"])),
            "interaction": float(np.sqrt(sigma2["interaction"])),
            "chip_related": float(np.sqrt(sigma2["chip"] + sigma2["interaction"])),
            "repeat": float(np.sqrt(sigma2["repeat"])),
            "gauge": float(np.sqrt(gauge_var)),
            "total": float(np.sqrt(total_var)),
        },
        "percent_contribution": pct,
        "percent_study_variation_gauge": float(study_pct),
        "shares_of_gauge": gauge_shares,
        "distinct_categories_ndc": None if ndc is None else float(ndc),
        "capability_index_snr": capability_snr,
        "notes": {
            "estimator": "balanced two-way random-effects ANOVA; negative variance estimates truncated to 0",
            "percent_contribution": "100 * sigma2_component / total_sigma2 (variance share)",
            "percent_study_variation_gauge": "100 * sigma_gauge / sigma_total (AIAG-style study variation; heuristic reference only)",
            "distinct_categories_ndc": "floor(1.41 * sigma_image / sigma_gauge); None when gauge variance is 0",
            "capability_index_snr": "sigma_image / sigma_gauge (not an AIAG standard index; a project-specific signal-to-noise ratio for margins)",
        },
    }


def statsmodels_anova_crosscheck(df: pd.DataFrame) -> dict[str, Any]:
    """Fit the same ANOVA with statsmodels OLS to verify the closed-form SS values."""

    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    model = smf.ols("margin ~ C(image_id) + C(chip_id) + C(image_id):C(chip_id)", data=df).fit()
    table = anova_lm(model, typ=2)
    closed = anova_from_tidy(df)
    return {
        "statsmodels_ss": {str(k): float(v) for k, v in table["sum_sq"].items()},
        "statsmodels_df": {str(k): float(v) for k, v in table["df"].items()},
        "closed_form_ss": {
            "image": closed["anova"]["image"]["ss"],
            "chip": closed["anova"]["chip"]["ss"],
            "interaction": closed["anova"]["interaction"]["ss"],
            "residual": closed["anova"]["repeat_error"]["ss"],
        },
        "note": "statsmodels term C(image_id):C(chip_id) corresponds to the closed-form interaction term; Residual corresponds to repeat_error.",
    }


def _stack_predictions(df: pd.DataFrame, n_chips: int, n_images: int, n_repeats: int) -> tuple[np.ndarray, np.ndarray]:
    """Return pred (chips, images, repeats) and margin (chips, images, repeats)."""

    chips = sorted(df["chip_id"].unique())
    images = sorted(df["image_id"].unique())
    chip_pos = {c: i for i, c in enumerate(chips)}
    image_pos = {im: i for i, im in enumerate(images)}
    preds = np.full((n_chips, n_images, n_repeats), -1, dtype=np.int64)
    margins = np.full((n_chips, n_images, n_repeats), np.nan, dtype=np.float64)
    for row in df.itertuples(index=False):
        ci = chip_pos[row.chip_id]
        ii = image_pos[row.image_id]
        ri = int(row.repeat)
        preds[ci, ii, ri] = int(row.pred)
        margins[ci, ii, ri] = float(row.margin)
    if np.any(preds < 0) or np.any(~np.isfinite(margins)):
        raise ValueError("Incomplete chip x image x repeat cube")
    return preds, margins


def kappa_summary(df: pd.DataFrame, n_chips: int, n_images: int, n_repeats: int) -> dict[str, Any]:
    preds, _ = _stack_predictions(df, n_chips, n_images, n_repeats)
    # Within-chip: for each chip, 30 items x 5 reads.
    per_chip = []
    for c in range(n_chips):
        # preds[c] is (n_images, n_repeats): items are images, raters are repeated reads.
        res = fleiss_kappa(preds[c])
        per_chip.append({"chip_id": c, **res})
    defined_within = [r["kappa"] for r in per_chip if r["kappa"] is not None]
    within_mean = float(np.mean(defined_within)) if defined_within else None

    # Chip majority: counts-only majority; ties -> smallest digit.
    counts = np.zeros((n_chips, n_images, 10), dtype=np.int64)
    for c in range(n_chips):
        for im in range(n_images):
            counts[c, im] = np.bincount(preds[c, im], minlength=10)
    chip_majority = voting_decision(counts.reshape(-1, 10)).reshape(n_chips, n_images)

    between = fleiss_kappa(chip_majority.T)  # items=images, raters=chips
    pairwise = mean_pairwise_cohen(chip_majority)
    # One chip's majority label for one image = 5 reads; labels are small integers.
    chip_majority_float = chip_majority.astype(np.int64)

    truth = df.drop_duplicates("image_id").sort_values("image_id")["true_label"].to_numpy(dtype=np.int64)
    against_truth_per_chip = []
    for c in range(n_chips):
        res = cohen_kappa(chip_majority_float[c], truth)
        res["chip_id"] = c
        against_truth_per_chip.append(res)
    defined_truth = [r["kappa"] for r in against_truth_per_chip if r["kappa"] is not None]
    against_truth_mean = float(np.mean(defined_truth)) if defined_truth else None
    pooled_majority_accuracy = float(np.mean(chip_majority_float == truth[None, :]))
    first_read_accuracy = accuracy(preds[:, :, 0], np.broadcast_to(truth[None, :], (n_chips, n_images)))

    from .kappa import _interpretation

    int_en, int_ko = _interpretation(within_mean)
    return {
        "within_chip": {
            "method": "Fleiss' kappa per chip (30 images x 5 repeated reads), then mean over chips",
            "mean_fleiss_kappa": within_mean,
            "min_chip_kappa": float(np.min(defined_within)) if defined_within else None,
            "max_chip_kappa": float(np.max(defined_within)) if defined_within else None,
            "n_chips_defined": len(defined_within),
            "per_chip": per_chip,
            "interpretation": int_en,
            "interpretation_ko": int_ko,
        },
        "between_chip": {
            "method": "Fleiss' kappa across 10 chip-majority labels for each image; plus mean pairwise Cohen's kappa",
            "fleiss_kappa": between,
            "pairwise_cohen": pairwise,
        },
        "against_truth": {
            "method": "Cohen's kappa per chip (chip majority label vs true digit), then mean over chips",
            "mean_cohen_kappa": against_truth_mean,
            "min_chip_kappa": float(np.min(defined_truth)) if defined_truth else None,
            "max_chip_kappa": float(np.max(defined_truth)) if defined_truth else None,
            "n_chips_defined": len(defined_truth),
            "pooled_majority_accuracy": pooled_majority_accuracy,
            "first_read_accuracy": first_read_accuracy,
            "per_chip": against_truth_per_chip,
        },
        "limitations": KAPPA_LIMITATIONS,
    }


def analyze_gauge(df: pd.DataFrame) -> dict[str, Any]:
    """Full AI-chip health check for one deviation condition."""

    variance = anova_from_tidy(df)
    design = variance["design"]
    preds, margins = _stack_predictions(df, design["n_chips"], design["n_images"], design["n_repeats"])
    kappa = kappa_summary(df, design["n_chips"], design["n_images"], design["n_repeats"])

    cell_preds = preds.transpose(1, 0, 2).reshape(design["n_images"] * design["n_chips"], design["n_repeats"])
    cell_margins = margins.transpose(1, 0, 2).reshape(design["n_images"] * design["n_chips"], design["n_repeats"])
    within_flip_mask = judgment_flip_mask(cell_preds)
    flip_within_chip = float(np.mean(within_flip_mask))
    within_repeat_sd_pooled = pooled_within_sd(cell_margins, ddof=1)

    # Chip disagreement at the image level: majority label per chip, first read per chip.
    counts = np.zeros((design["n_chips"], design["n_images"], 10), dtype=np.int64)
    for c in range(design["n_chips"]):
        for im in range(design["n_images"]):
            counts[c, im] = np.bincount(preds[c, im], minlength=10)
    chip_majority = voting_decision(counts.reshape(-1, 10)).reshape(design["n_chips"], design["n_images"])
    chip_disagreement_majority = flip_rate(chip_majority.T)
    chip_disagreement_first_read = flip_rate(preds[:, :, 0].T)

    # Difficulty breakdown.
    first_rows = df[df["repeat"] == 0].copy()
    meta = df.drop_duplicates("image_id").set_index("image_id")
    difficulties: dict[str, Any] = {}
    for difficulty in ["easy", "normal", "hard"]:
        image_ids = [im for im in sorted(meta.index) if meta.loc[im, "difficulty"] == difficulty]
        if not image_ids:
            continue
        pos = [sorted(meta.index).index(im) for im in image_ids]
        sub_cells = margins[:, pos, :].reshape(-1, design["n_repeats"])
        sub_preds = preds[:, pos, :].transpose(1, 0, 2).reshape(-1, design["n_repeats"])
        sub_majority = chip_majority[:, pos]
        sub_truth = meta.loc[image_ids, "true_label"].to_numpy(dtype=np.int64)
        difficulties[str(difficulty)] = {
            "n_images": len(image_ids),
            "first_read_accuracy": accuracy(preds[:, pos, 0], np.broadcast_to(sub_truth[None, :], (design["n_chips"], len(pos)))),
            "majority_accuracy": float(np.mean(sub_majority == sub_truth[None, :])),
            "flip_rate_within_chip": float(np.mean(judgment_flip_mask(sub_preds))),
            "chip_disagreement_rate": flip_rate(sub_majority.T),
            "mean_margin": float(np.mean(margins[:, pos, :])),
            "repeat_margin_sd_pooled": pooled_within_sd(sub_cells, ddof=1),
        }

    result: dict[str, Any] = {
        **variance,
        "kappa": kappa,
        "judgment_metrics": {
            "flip_rate_within_chip": flip_within_chip,
            "flip_definition": "image x chip cell: 5 repeated reads are not all identical",
            "within_repeat_margin_sd_pooled": within_repeat_sd_pooled,
            "chip_disagreement_rate_chip_majority": chip_disagreement_majority,
            "chip_disagreement_rate_first_read": chip_disagreement_first_read,
            "chip_disagreement_definition": "image: 10 chips' labels are not all identical",
            "pooled_first_read_accuracy": accuracy(preds[:, :, 0], meta.loc[sorted(meta.index), "true_label"].to_numpy(dtype=np.int64)[None, :]),
            "pooled_chip_majority_accuracy": kappa["against_truth"]["pooled_majority_accuracy"],
        },
        "difficulty_breakdown": difficulties,
    }
    return result


def json_safe_gauge(result: dict[str, Any]) -> dict[str, Any]:
    """Recursively convert numpy types / NaN to JSON-safe values."""

    def convert(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(k): convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating, float)):
            f = float(value)
            return None if not np.isfinite(f) else f
        if isinstance(value, (np.bool_,)):
            return bool(value)
        return value

    return convert(result)
