"""Evidence-linked diagnosis and solution recommendation for AI-chip health checks."""

from __future__ import annotations

from typing import Any

from .common import condition_id
from .config import Config

DIAGNOSIS_LABELS = {
    "stable": ("안정", "측정 시스템 변동이 상대적으로 작습니다."),
    "read_dominant": ("읽기 편차 우세", "반복 읽기에서 판정 여유 변동이 지배적입니다."),
    "chip_dominant": ("칩 간 편차 우세", "칩에 고정된 전도도 오차와 칩×사진 상호작용이 지배적입니다."),
    "mixed": ("읽기·칩 간 편차 혼합", "읽기 편차와 칩 관련 편차가 모두 큽니다."),
}


def _method_evidence(exp2_condition: dict[str, Any], method: str, baseline: str = "fixed_1") -> dict[str, Any] | None:
    methods = exp2_condition.get("methods", {})
    if method not in methods or baseline not in methods:
        return None
    m = methods[method]
    b = methods[baseline]
    return {
        "method": method,
        "baseline": baseline,
        "accuracy": m.get("accuracy"),
        "baseline_accuracy": b.get("accuracy"),
        "accuracy_gain_pp": (float(m["accuracy"]) - float(b["accuracy"])) * 100.0,
        "flip_rate": m.get("flip_rate"),
        "baseline_flip_rate": b.get("flip_rate"),
        "flip_reduction_pp": (float(b["flip_rate"]) - float(m["flip_rate"])) * 100.0,
        "mean_reads": m.get("mean_reads"),
        "baseline_mean_reads": b.get("mean_reads"),
        "chip_disagreement_rate": m.get("chip_disagreement_rate"),
        "baseline_chip_disagreement_rate": b.get("chip_disagreement_rate"),
    }


def recommend_for_condition(
    cfg: Config,
    mode: str,
    level_pct: float,
    gauge_result: dict[str, Any],
    exp2_condition: dict[str, Any] | None,
) -> dict[str, Any]:
    """Diagnose component shares and attach evidence from Experiment 2 (same mode/level)."""

    rec_cfg = cfg.recommendation
    gauge_var = float(gauge_result["variance_components"]["gauge"])
    total_var = float(gauge_result["variance_components"]["total"])
    gauge_pct_total = float(gauge_result["percent_contribution"]["gauge"]) if total_var > 0 else 0.0
    shares = gauge_result["shares_of_gauge"]
    repeat_share = float(shares["repeat"])
    chip_related_share = float(shares["chip_related"])
    chip_share = float(shares["chip"])
    interaction_share = float(shares["interaction"])

    negligible_pct = float(rec_cfg.gauge_pct_significance_threshold)
    dominant = float(rec_cfg.dominant_component_share_threshold)
    mixed_threshold = float(rec_cfg.mixed_component_share_threshold)
    jm = gauge_result.get("judgment_metrics", {})
    observed_flip = float(jm.get("flip_rate_within_chip", 0.0) or 0.0)
    observed_chip_disagreement = float(jm.get("chip_disagreement_rate_chip_majority", 0.0) or 0.0)
    variance_below_reference = gauge_pct_total < negligible_pct
    stable = gauge_var <= 1e-12 or (
        variance_below_reference and observed_flip <= 1e-12 and observed_chip_disagreement <= 1e-12
    )

    if stable:
        diagnosis = "stable"
        candidates: list[str] = []
        primary = "none"
        if gauge_var <= 1e-12:
            rationale = "Gauge 분산 추정값이 0입니다. 관측된 반복 판정 뒤집힘과 칩 간 불일치도 없습니다."
        else:
            rationale = (
                f"Gauge 변동이 전체 분산의 {gauge_pct_total:.2f}%로 기준({negligible_pct:.1f}%) 미만이고, "
                "관측된 반복 판정 뒤집힘과 칩 간 불일치도 없습니다. 기본 판정을 유지하는 것이 합리적입니다."
            )
    elif repeat_share >= dominant:
        diagnosis = "read_dominant"
        candidates = ["adaptive", "fixed_3", "fixed_5"]
        primary = "adaptive"
        rationale = (
            f"Gauge 변동 중 반복 읽기 성분이 {repeat_share*100:.1f}%입니다. "
            "매 읽기 새로 생기는 잡음은 같은 칩에서 여러 번 읽어 평균·다수결로 줄일 수 있습니다."
        )
    elif chip_related_share >= dominant:
        diagnosis = "chip_dominant"
        candidates = ["variation_aware", "variation_aware_fixed_3"]
        primary = "variation_aware"
        rationale = (
            f"Gauge 변동 중 칩 간 성분 {chip_share*100:.1f}%와 상호작용 {interaction_share*100:.1f}%를 합하면 "
            f"{chip_related_share*100:.1f}%입니다. 같은 칩을 반복 읽어도 고정된 칩 오차는 그대로이므로, "
            "학습 때 편차를 경험한 모델이나 반복 읽기를 조합한 전략을 검증합니다."
        )
    elif repeat_share >= mixed_threshold and chip_related_share >= mixed_threshold:
        diagnosis = "mixed"
        candidates = ["variation_aware_fixed_3", "variation_aware", "adaptive", "fixed_3"]
        primary = "variation_aware_fixed_3"
        rationale = (
            f"반복 읽기 성분 {repeat_share*100:.1f}%와 칩 관련 성분 {chip_related_share*100:.1f}%가 모두 "
            f"{mixed_threshold*100:.0f}% 이상입니다. 한 가지 방법만으로는 부족할 수 있으므로 "
            "편차 고려 학습과 다수결을 조합한 전략을 우선 검증합니다."
        )
    else:
        if repeat_share >= chip_related_share:
            diagnosis = "read_dominant"
            candidates = ["adaptive", "fixed_3", "fixed_5"]
            primary = "adaptive"
        else:
            diagnosis = "chip_dominant"
            candidates = ["variation_aware", "variation_aware_fixed_3"]
            primary = "variation_aware"
        rationale = (
            f"뚜렷한 60% 우세 성분은 없지만 반복 {repeat_share*100:.1f}%, 칩 관련 {chip_related_share*100:.1f}% 중 "
            f"상대적으로 큰 성분을 기준으로 판단했습니다. 두 성분의 절대 크기가 모두 작지 않은지 함께 확인하세요."
        )

    if diagnosis != "stable" and variance_below_reference:
        rationale += (
            f" 다만 Gauge 분산 비율({gauge_pct_total:.2f}%)은 전체 사진 간 분산이 커서 낮게 보일 수 있습니다. "
            f"실제 반복 뒤집힘 {observed_flip*100:.1f}%, 칩 간 불일치 {observed_chip_disagreement*100:.1f}%가 관측되어 "
            "판정 불안정을 무시하지 않고 성분 비율로 원인을 진단했습니다."
        )

    evidence: list[dict[str, Any]] = []
    if exp2_condition is not None and candidates:
        for method in candidates:
            ev = _method_evidence(exp2_condition, method)
            if ev is not None:
                evidence.append(ev)
    primary_evidence = next((e for e in evidence if e["method"] == primary), None)
    if primary_evidence is not None:
        supports = (
            primary_evidence["accuracy_gain_pp"] > 0.05
            or primary_evidence["flip_reduction_pp"] > 0.5
            or (primary_evidence["mean_reads"] < 1.5 and primary_evidence["accuracy_gain_pp"] >= -0.05)
        )
        if diagnosis in ("read_dominant", "mixed") and primary_evidence["mean_reads"] > 1.5:
            supports = supports and (primary_evidence["accuracy_gain_pp"] > -0.05)
        primary_evidence["evidence_supports_primary"] = bool(supports)
        if supports:
            evidence_note = (
                f"실험 2의 같은 조건({mode}, {level_pct}%)에서 {primary}는 fixed_1 대비 "
                f"정확도 {primary_evidence['accuracy_gain_pp']:+.2f}%p, "
                f"판정 뒤집힘 {primary_evidence['flip_reduction_pp']:+.2f}%p(양수=감소), "
                f"평균 읽기 {primary_evidence['mean_reads']:.2f}회를 기록했습니다."
            )
        else:
            evidence_note = (
                f"실험 2의 같은 조건({mode}, {level_pct}%)에서 {primary}의 개선이 기대만큼 크지 않았습니다 "
                f"(정확도 {primary_evidence['accuracy_gain_pp']:+.2f}%p, 뒤집힘 {primary_evidence['flip_reduction_pp']:+.2f}%p, "
                f"평균 읽기 {primary_evidence['mean_reads']:.2f}회). 이 조건에서는 다른 후보를 함께 비교해야 합니다."
            )
    elif candidates:
        evidence_note = "같은 조건의 실험 2 근거가 없어 권고는 성분 비율에만 기반합니다. 실험 2를 먼저 확인하세요."
    else:
        evidence_note = "추가 해결책이 필요하지 않다고 진단되었습니다."

    label_ko, summary_ko = DIAGNOSIS_LABELS[diagnosis]
    return {
        "mode": mode,
        "level_pct": level_pct,
        "condition_id": condition_id(mode, level_pct),
        "diagnosis": diagnosis,
        "diagnosis_ko": label_ko,
        "diagnosis_summary_ko": summary_ko,
        "gauge_pct_of_total": gauge_pct_total,
        "shares_of_gauge": {
            "repeat": repeat_share,
            "chip": chip_share,
            "interaction": interaction_share,
            "chip_related": chip_related_share,
        },
        "thresholds_used": {
            "gauge_pct_significance": negligible_pct,
            "dominant_share": dominant,
            "mixed_share": mixed_threshold,
        },
        "recommended_primary": primary,
        "candidate_methods": candidates,
        "rationale_ko": rationale,
        "evidence_condition": condition_id(mode, level_pct) if exp2_condition is not None else None,
        "evidence": evidence,
        "evidence_note_ko": evidence_note,
        "evidence_supports_primary": None if primary_evidence is None else primary_evidence["evidence_supports_primary"],
        "adoption_rule_ko": "권고는 성분 비율 기반 진단과 같은 조건 실험 2의 실제 비교를 함께 제시한다. 실험 근거가 약하면 무조건 채택하지 말고 후보를 더 비교한다.",
        "disclaimer_ko": "임계값(우세 60%, 혼합 25%, 무시 10%)은 AIAG 참고 기준을 응용한 발견적 기준이며 인증 기준이 아니다. 가상 모델의 시뮬레이션 결과다.",
    }
