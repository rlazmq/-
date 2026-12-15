"""Generate the Korean summary report from completed Python experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import read_json, write_json
from .config import Config, project_path


def _pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def _pct_points(value: float | None, digits: int = 1) -> str:
    """Format a value that is already expressed in percent points (not a 0..1 fraction)."""
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}%"


def _num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def generate_report(cfg: Config) -> Path:
    results_dir = project_path(cfg, "results_dir")
    exp1 = read_json(results_dir / "exp1" / "exp1_summary.json")
    exp2 = read_json(results_dir / "exp2" / "exp2_summary.json")
    exp3 = read_json(results_dir / "exp3" / "exp3_summary.json")
    exp4 = read_json(results_dir / "exp4" / "exp4_summary.json")
    blind = read_json(results_dir / "blind" / "blind_diagnosis_result.json")
    recs = read_json(results_dir / "recommendations.json")["conditions"]
    test_metrics = read_json(results_dir / "test_metrics.json")
    manifest = read_json(results_dir / "data_manifest.json")
    tuning = read_json(results_dir / "tuning" / "threshold_tuning.json")

    lines: list[str] = []
    lines.append("# Memristor AI Gauge Lab — 전체 실험 요약 보고서")
    lines.append("")
    lines.append("> **중요:** 모든 수치는 MNIST와 가상 멤리스터 모델로 만든 시뮬레이션이다. 실제 반도체 칩을 측정한 값이 아니다.")
    lines.append("> 전도도 범위(1.4–3.5 mS), 64단계, 편차 수준, 학습 조건은 연구 계획서 기반의 **잠정 설정값**이다.")
    lines.append("")
    lines.append(f"- 생성 기준: Python 연구 엔진 v1.0.0, seed={cfg.seed}")
    lines.append("- 연구 계산의 기준: Python 결과 JSON. React 웹 대시보드는 같은 JSON과 내보낸 가중치를 사용한다.")
    lines.append("")

    # 1. Data and models
    lines.append("## 1. 데이터 분리와 모델")
    lines.append("")
    lines.append(f"- MNIST 공식 train 60,000장을 seed {manifest['split_seed']}로 분리: 학습 {manifest['sizes']['train']:,}장 / 검증 {manifest['sizes']['validation']:,}장.")
    lines.append(f"- 공식 test {manifest['sizes']['test']:,}장은 최종 평가 전용. 학습 인덱스와 검증 인덱스의 교집합: {manifest['train_validation_index_overlap']}개.")
    lines.append("- 최종 평가 데이터는 학습, 조기 종료, 임계값 조정, 난이도 선정에 사용하지 않았다. 검증 데이터는 조기 종료·임계값 조정·난이도 선정·Gauge 이미지 선정에만 사용했다.")
    lines.append("- 신경망 구조: 784 → 128 (ReLU) → 10. 편향은 교차 어레이 읽기 후 디지털로 더한다.")
    lines.append("")
    lines.append(
        _table(
            ["모델", "학습 조건", "검증 정확도(선택 기준)", "최종 평가 정확도(편차 0%)"],
            [
                [
                    "일반 MLP (float)",
                    "편차 없음, 64단계 양자화 없음",
                    f"{training_summary_val(results_dir, 'plain')} (참고)",
                    _pct(test_metrics["plain_float_accuracy"]),
                ],
                [
                    "기준 멤리스터 모델",
                    "위 일반 학습 가중치를 64단계 차동 전도도로 사상",
                    f"{training_summary_val(results_dir, 'plain')}",
                    _pct(test_metrics["baseline_memristor_clean_accuracy"]),
                ],
                [
                    "편차 고려 학습 모델",
                    "학습 중 읽기 5% + 소자 간 5%, 64단계 양자화, STE",
                    f"{training_summary_val(results_dir, 'variation_aware')}",
                    _pct(test_metrics["variation_aware_memristor_clean_accuracy"]),
                ],
            ],
        )
    )
    lines.append("")
    lines.append(
        f"- 양자화로 인한 정확도 차이(기준 멤리스터 − float): **{test_metrics['quantization_accuracy_gap_pp']:+.2f}%p**. "
        f"편차 고려 학습 모델과 기준 모델의 0% 편차 차이: **{test_metrics['variation_aware_vs_baseline_clean_gap_pp']:+.2f}%p**."
    )
    lines.append("")

    # 2. Exp 1
    lines.append("## 2. 실험 1 — 편차와 판정 재현성")
    lines.append("")
    lines.append("최종 평가 10,000장. 기준 칩 1개에서 이미지마다 10회 반복 읽기, 별도로 10개 칩에서 이미지마다 1회 읽기. 정확도와 일관성을 별도 지표로 보고한다.")
    lines.append("")
    rows = []
    for c in exp1["conditions"]:
        rows.append(
            [
                c["mode"],
                f"{c['level_pct']}%",
                _pct(c["accuracy_read_mean"], 2),
                _pct(c["accuracy_majority_10"], 2),
                _pct(c["flip_rate"]),
                _pct(c["chip_disagreement_rate"]),
                f"{c['device_clipped_cells_primary']:,} / {c['read_expected_clipped_cells_per_read_primary']:.1f}",
            ]
        )
    lines.append(_table(["편차 종류", "수준", "정확도(10회 평균)", "정확도(10회 다수결)", "판정 뒤집힘", "칩 간 불일치", "클리핑(칩 생성 / 읽기 1회 기대)"], rows))
    lines.append("")
    lines.append("- 소자 간 편차만 있는 조건에서 같은 칩의 반복 판정 뒤집힘은 0이지만, 칩 간 불일치는 커진다. 읽기 편차만 있는 조건에서는 반대 경향이 나타난다.")
    lines.append("- 읽기 편차의 클리핑 횟수는 셀별 절단 정규분포 모멘트에서 계산한 읽기 1회당 기대 셀 수다. 칩 생성 클리핑은 실제로 센 셀 수다.")
    lines.append("")

    # 3. Exp 2
    lines.append("## 3. 실험 2 — 해결 방법 비교")
    lines.append("")
    lines.append(
        "최종 평가 10,000장 × 가상 칩 5개 × 조건마다 10회 독립 판정 시행. 적응형 다수결 임계값은 검증 데이터 2,000장에서만 조정했다"
        f"(정확도 최고값 − {tuning['accuracy_slack']*100:.1f}%p 이내 후보 중 평균 읽기 최소)."
    )
    lines.append("")
    rows = []
    for mode in ("read", "device", "both"):
        for level in (5, 10, 20):
            cond = next(c for c in exp2["conditions"] if c["mode"] == mode and c["level_pct"] == level)
            for method in ("fixed_1", "fixed_3", "fixed_5", "adaptive", "variation_aware", "variation_aware_fixed_3"):
                m = cond["methods"][method]
                rows.append(
                    [
                        f"{mode} {level}%",
                        method,
                        _pct(m["accuracy"], 2),
                        _pct(m["flip_rate"]),
                        f"{m['mean_reads']:.2f}",
                        _num(m["accuracy_per_read"] if m["accuracy_per_read"] is not None else None),
                    ]
                )
    lines.append(_table(["조건", "방법", "정확도", "판정 뒤집힘", "평균 읽기", "정확도/읽기"], rows))
    lines.append("")
    lines.append("- 전체 0/1/2/5/10/20% 결과는 `results/exp2/exp2_metrics.csv`에 있다. 적응형 임계값은 조건별로 다르며 `results/tuning/threshold_tuning.json`에 기록했다.")
    lines.append("- `accuracy_per_read = accuracy / mean_reads`는 참고용 비율이며 단독 품질 점수가 아니다.")
    lines.append("")

    # 4. Exp 3
    lines.append("## 4. 실험 3 — AI 칩 Gauge R&R 건강검진")
    lines.append("")
    sel = exp3["selection"]
    lines.append(
        f"검증 데이터에서 기준 멤리스터 모델(편차 0%)의 판정 여유로 이미지 30장을 선정했다(쉬움 10, 보통 10, 어려움 10; 30장 기준 clean 정확도 {_pct(sel['clean_accuracy_on_30'])}). "
        f"가상 칩 10개 × 5회 반복 = 조건마다 1,500회 관측. seed={exp3['seed']}."
    )
    lines.append("")
    rows = []
    for c in exp3["conditions"].values():
        k = c["kappa"]
        rows.append(
            [
                f"{c['mode']} {c['level_pct']}%",
                _pct_points(c["percent_study_variation_gauge"]),
                _pct_points(c["percent_contribution"]["gauge"]),
                _pct(c["shares_of_gauge"]["repeat"]),
                _pct(c["shares_of_gauge"]["chip_related"]),
                _num(c["capability_index_snr"], 2),
                _num(c["distinct_categories_ndc"], 0),
                _pct(c["judgment_metrics"]["flip_rate_within_chip"]),
                _num(k["within_chip"]["mean_fleiss_kappa"], 3),
                _num(k["between_chip"]["fleiss_kappa"]["kappa"], 3),
                _num(k["against_truth"]["mean_cohen_kappa"], 3),
                _pct(c["judgment_metrics"]["pooled_chip_majority_accuracy"]),
            ]
        )
    lines.append(
        _table(
            ["조건", "%GRR(총분산)", "Gauge 분산 기여", "반복 share", "칩 관련 share", "판정 능력(SNR)", "ndc", "반복 뒤집힘", "칩 내 Fleiss κ", "칩 간 Fleiss κ", "정답 대비 Cohen κ", "다수결 정확도"],
            rows,
        )
    )
    lines.append("")
    lines.append("- `%GRR(총분산)` = 100·σ_gauge/σ_total (AIAG 방식의 study variation, 참고용)이고, `Gauge 분산 기여` = 100·σ²_gauge/σ²_total (Gauge = 칩+상호작용+반복)이다. 두 값은 서로 다르다. 진단 규칙의 'Gauge 분산이 전체의 10% 미만' 기준은 분산 기여를 쓴다. 사진 난이도를 넓게 섞었기 때문에 사진 간 분산이 커서 Gauge 비율이 낮게 보일 수 있다. 따라서 %GRR만으로 안정을 판단하지 않고 실제 뒤집힘·불일치와 성분 비율을 함께 본다.")
    lines.append("- `반복 share + 칩 관련 share = 100%` (gauge 분산 기준). `칩 관련 = 칩 간 + 사진×칩 상호작용`.")
    lines.append("- 판정 능력 지수(SNR) = σ_image / σ_gauge. AIAG 표준 지수가 아니라 이 프로젝트에서 정의한 신호 대 잡음비다. ndc = floor(1.41 × σ_image / σ_gauge).")
    lines.append(f"- statsmodels OLS 교차검증(기본 조건 {exp3['statsmodels_anova_crosscheck']['condition_id']}): SS 최대 절대 차이 {exp3['statsmodels_anova_crosscheck']['max_abs_ss_difference']:.3e}.")
    lines.append("- 카파 한계: 범주 유행과 평가자 편향에 민감하고, 카파 역설이 가능하며, 숫자의 순서를 고려하지 않는다. 30장 표본이라 신뢰구간이 넓고, 같은 칩 반복 읽기의 독립성 가정도 근사다.")
    lines.append("")

    # 5. Recommendations
    lines.append("## 5. 진단별 권고와 실험 2 근거")
    lines.append("")
    rows = []
    for c in exp3["conditions"].values():
        r = recs[c["condition_id"] if "condition_id" in c else f"{c['mode']}_{c['level_pct']}"]
        ev = next((e for e in r["evidence"] if e["method"] == r["recommended_primary"]), None)
        rows.append(
            [
                r["condition_id"],
                r["diagnosis_ko"],
                r["recommended_primary"],
                f"{ev['accuracy_gain_pp']:+.2f}%p" if ev else "—",
                f"{ev['flip_reduction_pp']:+.2f}%p" if ev else "—",
                f"{ev['mean_reads']:.2f}" if ev else "—",
                "예" if r["evidence_supports_primary"] else ("—" if r["evidence_supports_primary"] is None else "아니오"),
            ]
        )
    lines.append(_table(["조건", "진단", "주 권고", "정확도 변화(fixed_1 대비)", "뒤집힘 감소", "평균 읽기", "근거가 권고를 지지"], rows))
    lines.append("")
    lines.append("- 진단 임계값: gauge 분산이 전체의 10% 미만이고 실제 뒤집힘·칩 불일치가 모두 0일 때만 안정. 반복 share ≥ 60% → 읽기 우세, 칩 관련 share ≥ 60% → 칩 간 우세, 두 share 모두 ≥ 25%이면서 어느 쪽도 60% 미만 → 혼합. 발견적 기준이며 인증 기준이 아니다.")
    lines.append("- 실험 2 근거가 기대만큼 개선을 보이지 않으면 '근거가 권고를 지지: 아니오'로 표시했다. 이 경우 다른 후보를 함께 비교해야 한다.")
    lines.append("")

    # 6. Exp 4
    lines.append("## 6. 실험 4 — 3σ 재판정 규칙")
    lines.append("")
    lines.append(
        "최종 평가 10,000장, 기준 칩 1개, 조건마다 10회 독립 판정 시행. σ는 실험 3의 같은 조건 반복성 표준편차다. "
        "평균 확률의 판정 여유가 임계값보다 크면 중단하고, 이하이면 최대 5회까지 추가 읽기 후 다수결한다."
    )
    lines.append("")
    rows = []
    for mode in ("read", "both"):
        for level in (5, 10, 20):
            cond = next(c for c in exp4["conditions"] if c["mode"] == mode and c["level_pct"] == level)
            for method in ("fixed_1", "fixed_3", "adaptive_tuned", "three_sigma", "fixed_5"):
                m = cond["methods"][method]
                rows.append(
                    [
                        f"{mode} {level}%",
                        method,
                        f"{cond['three_sigma_threshold']:.4f}",
                        _pct(m["accuracy"], 2),
                        _pct(m["flip_rate"]),
                        f"{m['mean_reads']:.2f}",
                        _num(m["accuracy_per_read"], 3) if m["accuracy_per_read"] is not None else "—",
                    ]
                )
    lines.append(_table(["조건", "방법", "3σ 임계값", "정확도", "판정 뒤집힘", "평균 읽기", "정확도/읽기"], rows))
    lines.append("")
    lines.append("- 소자 간 편차만 있는 조건에서는 σ_repeat=0이므로 3σ=0이 되어 첫 읽기에서 종료한다. 이는 버그가 아니라 반복성만 반영하는 3σ 규칙의 구조적 한계다.")
    lines.append("- 3σ 규칙은 칩 간 고정 편차를 보정하지 않으며, 정확도를 보장하지 않는다. 확률 보정(calibration)도 하지 않았다. 3σ가 정확도에서 이기더라도 읽기 비용이 늘 수 있으므로 정확도와 평균 읽기 횟수를 함께 본다.")
    lines.append("- 전체 18개 조건 결과는 `results/exp4/exp4_metrics.csv`에 있다.")
    lines.append("")

    # 7. Blind
    lines.append("## 7. 블라인드 진단")
    lines.append("")
    lines.append(
        f"- 자동 최근접 이웃 분류기(실험 3 진단표 참조): 편차 종류 정확도 **{blind['accuracy_mode']*100:.0f}%**, 정확한 편차 수준 **{blind['accuracy_level_exact']*100:.0f}%**, 상대 크기(낮음/중간/높음) **{blind['accuracy_relative_size']*100:.0f}%**."
    )
    lines.append("- `results/blind/blind_analysis_only.json`에는 정답 라벨이 없고, `blind_answer_key.json`에 정답을 분리했다. 측정 원자료는 `blind_measurements.csv.gz`에 있다.")
    lines.append("- **사람 블라인드 테스트는 수행되지 않았다.** 자동 분류기는 같은 30장 이미지와 같은 모델 가정을 사용하므로 파이프라인 점검이며, 팀원이 분석 전용 파일만 보고 진단하는 실제 블라인드 테스트를 별도로 해야 한다.")
    lines.append("")
    rows = []
    for c in blind["cases"]:
        rows.append(
            [
                str(c["case_id"]),
                c["condition_id"],
                f"{c['predicted_mode']} {c['predicted_level_pct']:g}%",
                "일치" if c["condition_correct"] else ("종류만 일치" if c["mode_correct"] else "불일치"),
            ]
        )
    lines.append(_table(["세트", "숨긴 실제 조건", "자동 진단 결과", "판정"], rows))
    lines.append("")

    # 8. Exp 5
    lines.append("## 8. 실험 5 — 선택 연구(보류)")
    lines.append("")
    lines.append("- 상태: **보류(deferred)**. 연구 계획서의 비선형성 약 0.84, 약 0.19는 검증 전 잠정값이다.")
    lines.append("- 검증된 비선형성 방정식과 펄스 폭 모델 없이 임의의 수식을 만들지 않았다. 물리 모델이 확인되면 소자 개선 조건과 학습·판정 개선 조건을 같은 평가 틀로 비교해야 한다.")
    lines.append("")

    # 9. Files and reproduction
    lines.append("## 9. 파일과 재현 방법")
    lines.append("")
    lines.append("- 설정: `config/experiment.json` (모든 실험 조건, 시드, 전도도 범위, 양자화 단계, 3σ 배수, 최대 재판정 횟수)")
    lines.append("- Python 엔진: `python/memristor_ai/`, 테스트: `python/tests/`, 웹: `web/`")
    lines.append("- 실험별 설정 JSON, 지표 CSV, 추론 CSV, 그림 PNG, 요약 JSON이 `results/` 아래에 저장된다.")
    lines.append("- 재현 명령(프로젝트 루트):")
    lines.append("")
    lines.append("```bash")
    lines.append(".venv/bin/python -m memristor_ai.cli all")
    lines.append("# 또는 단계별: prepare-data → train → exp2 → exp3 → exp4 → exp1 → blind → export-web → report")
    lines.append(".venv/bin/python -m pytest python/tests -q")
    lines.append("cd web && npm install && npm test && npm run build")
    lines.append("```")
    lines.append("")
    lines.append("> 실제 칩 측정이 아닌 가상 모델 시뮬레이션이다. 편차 모델과 전도도 범위는 잠정 가정이며, 실제 소자 측정으로 검증되어야 한다.")
    lines.append("")

    out_path = results_dir / "SUMMARY_REPORT.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {out_path}", flush=True)
    return out_path


def training_summary_val(results_dir: Path, variant: str) -> str:
    summary_path = results_dir.parent / "artifacts" / "training_summary.json"
    try:
        s = read_json(summary_path)
        return _pct(s[variant]["best_clean_memristor_val_accuracy"], 2)
    except Exception:
        return "—"
