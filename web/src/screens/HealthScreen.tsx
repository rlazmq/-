import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ClipboardCheck,
  EyeOff,
  Lightbulb,
  Microscope,
  RotateCcw,
  Scale,
  Target,
  XCircle,
} from 'lucide-react';
import {
  Badge,
  Card,
  InfoNote,
  ModeLevelSelector,
  SectionTitle,
  StatCard,
  type Tone,
} from '../components/ui';
import {
  BLIND_MODE_LABELS,
  cn,
  DIFFICULTY_LABELS,
  METHOD_LABELS,
  METHOD_SHORT,
  MODE_COLORS,
  MODE_LABELS,
  normalizeLevels,
  pct,
  RELATIVE_SIZE_LABELS,
  signedPp,
  smallLevel,
} from '../lib/format';
import type {
  BlindCase,
  Difficulty,
  Exp3Condition,
  ExperimentsFile,
  Mode,
} from '../lib/types';

interface HealthScreenProps {
  experiments: ExperimentsFile;
}

type RelativeSize = 'low' | 'medium' | 'high';

interface BlindGuess {
  mode: Mode;
  size: RelativeSize;
}

const VARIANCE_COLORS = {
  image: '#7c7c7c',
  chip: '#ffa42b',
  interaction: '#539df5',
  repeat: '#1ed760',
} as const;

const FEATURE_LABELS: Record<string, string> = {
  log_repeat_sd: 'log(반복성 σ)',
  log_chip_related_sd: 'log(칩 관련 σ)',
  study_variation_gauge_fraction: '%GRR ÷ 100',
};

function diagnosisTone(diagnosis: string): Tone {
  if (diagnosis === 'stable') return 'green';
  if (diagnosis === 'read_dominant') return 'blue';
  if (diagnosis === 'chip_dominant') return 'amber';
  return 'violet';
}

function kappaTone(kappa: number | null): Tone {
  if (kappa === null) return 'slate';
  if (kappa >= 0.8) return 'green';
  if (kappa >= 0.6) return 'teal';
  if (kappa >= 0.4) return 'amber';
  return 'red';
}

function kappaColor(kappa: number | null): string {
  if (kappa === null) return 'text-slate-400';
  if (kappa >= 0.8) return 'text-emerald-700';
  if (kappa >= 0.6) return 'text-accent-teal';
  if (kappa >= 0.4) return 'text-accent-amber';
  return 'text-accent-red';
}

function fmtKappa(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value.toFixed(3);
}

function MetricPill({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-[#1f1f1f] px-3 py-2">
      <p className="text-[10px] font-medium text-slate-400">{label}</p>
      <p className="num mt-0.5 text-sm font-semibold text-slate-800">{value}</p>
    </div>
  );
}

function KappaCard({
  title,
  subtitle,
  kappa,
  interpretation,
  detail,
}: {
  title: string;
  subtitle: string;
  kappa: number | null;
  interpretation: string | null;
  detail: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4">
      <p className="text-xs font-bold text-slate-800">{title}</p>
      <p className="mt-0.5 min-h-[32px] text-[11px] leading-4 text-slate-500">{subtitle}</p>
      <div className="mt-2 flex flex-wrap items-baseline justify-between gap-2">
        <span className={cn('num text-[30px] font-semibold leading-none', kappaColor(kappa))}>{fmtKappa(kappa)}</span>
        <Badge tone={kappaTone(kappa)}>{interpretation ?? '정의 불가'}</Badge>
      </div>
      <p className="mt-2.5 text-[11px] leading-5 text-slate-500">{detail}</p>
    </div>
  );
}

function BlindCasePanel({
  blindCase,
  guess,
  revealed,
  draftMode,
  draftSize,
  onDraftMode,
  onDraftSize,
  onSubmit,
}: {
  blindCase: BlindCase;
  guess: BlindGuess | undefined;
  revealed: boolean;
  draftMode: Mode | null;
  draftSize: RelativeSize | null;
  onDraftMode: (mode: Mode) => void;
  onDraftSize: (size: RelativeSize) => void;
  onSubmit: () => void;
}) {
  const d = blindCase.diagnostics;
  const [pRepeat, pChip, pInter, pImage] = [
    d.percent_contribution.repeat,
    d.percent_contribution.chip,
    d.percent_contribution.interaction,
    d.percent_contribution.image,
  ];
  const difficultyOrder: Difficulty[] = ['easy', 'normal', 'hard'];

  return (
    <div className="mt-5 grid grid-cols-1 gap-5 xl:grid-cols-12">
      {/* Diagnostic data */}
      <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4 sm:p-5 xl:col-span-7">
        <div className="flex items-start justify-between gap-3">
          <div>
            <p className="eyebrow mb-1">Diagnostic sheet</p>
            <h4 className="flex items-center gap-2 text-sm font-bold text-ink-900">
              <Microscope className="h-4 w-4 text-accent-teal" aria-hidden />
              세트 {blindCase.case_id} 진단 자료 (30장 × 10칩 × 5회)
            </h4>
          </div>
          <Badge tone="slate">정답 비공개</Badge>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3">
          <MetricPill label="Gauge R&R (% of total)" value={`${d.percent_study_variation_gauge.toFixed(1)}%`} />
          <MetricPill label="반복성 σ_repeat" value={d.sigma.repeat.toFixed(3)} />
          <MetricPill label="칩 관련 σ" value={d.sigma.chip_related.toFixed(3)} />
          <MetricPill label="반복 뒤집힘" value={pct(d.judgment_metrics.flip_rate_within_chip, 1)} />
          <MetricPill label="칩 불일치 (다수결)" value={pct(d.judgment_metrics.chip_disagreement_rate_chip_majority, 1)} />
          <MetricPill label="Gauge 중 반복 비중" value={pct(d.shares_of_gauge.repeat, 1)} />
          <MetricPill label="Gauge 중 칩 관련 비중" value={pct(d.shares_of_gauge.chip_related, 1)} />
          <MetricPill label="같은 칩 반복 κ (Fleiss)" value={fmtKappa(d.kappa_summary.within_chip_mean_fleiss_kappa)} />
          <MetricPill label="정답 대비 κ (Cohen)" value={fmtKappa(d.kappa_summary.against_truth_mean_cohen_kappa)} />
        </div>

        <div className="mt-4">
          <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-400">분산 기여 (%)</p>
          <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-100">
            {[
              { v: pImage, c: VARIANCE_COLORS.image, label: '사진 간' },
              { v: pChip, c: VARIANCE_COLORS.chip, label: '칩 간' },
              { v: pInter, c: VARIANCE_COLORS.interaction, label: '상호작용' },
              { v: pRepeat, c: VARIANCE_COLORS.repeat, label: '반복' },
            ].map((seg) =>
              seg.v > 0 ? (
                <div
                  key={seg.label}
                  style={{ width: `${seg.v}%`, backgroundColor: seg.c }}
                  title={`${seg.label} ${seg.v.toFixed(1)}%`}
                />
              ) : null,
            )}
          </div>
          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[10px] text-slate-500">
            <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-[#7c7c7c]" />사진 {pImage.toFixed(1)}%</span>
            <span><span className="mr-1 inline-block h-2 w-2 rounded-sm bg-[#ffa42b]" />칩 {pChip.toFixed(1)}%</span>
            <span><span className="mr-1 inline-block h-2 w-2 rounded-sm bg-[#539df5]" />상호작용 {pInter.toFixed(1)}%</span>
            <span><span className="mr-1 inline-block h-2 w-2 rounded-sm bg-[#1ed760]" />반복 {pRepeat.toFixed(1)}%</span>
          </div>
        </div>

        <div className="mt-4 border-t border-slate-200 pt-3">
          <p className="mb-2 text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-400">자동 분류기 입력 특징</p>
          <div className="flex flex-wrap gap-2">
            {blindCase.diagnostic_features.feature_names.map((name, i) => (
              <span key={name} className="rounded-lg border border-slate-200 bg-[#1f1f1f] px-2.5 py-1 font-mono text-[10px] text-slate-600">
                {FEATURE_LABELS[name] ?? name} = {blindCase.diagnostic_features.values[i].toFixed(3)}
              </span>
            ))}
          </div>
        </div>

        <details className="mt-3 text-[11px] text-slate-500">
          <summary className="cursor-pointer font-semibold text-slate-600">난이도별 요약 보기</summary>
          <div className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-3">
            {difficultyOrder.map((diff) => (
              <div key={diff} className="rounded-lg border border-slate-200 bg-[#1f1f1f] px-2.5 py-2">
                <p className="font-semibold text-slate-700">{DIFFICULTY_LABELS[diff]}</p>
                <p className="mt-1">다수결 정확도 {pct(d.difficulty_breakdown[diff].majority_accuracy, 1)}</p>
                <p>반복 뒤집힘 {pct(d.difficulty_breakdown[diff].flip_rate_within_chip, 1)}</p>
                <p>평균 여유 {d.difficulty_breakdown[diff].mean_margin.toFixed(3)}</p>
              </div>
            ))}
          </div>
        </details>
      </div>

      {/* Guess panel */}
      <div className="rounded-2xl border border-slate-200 bg-[#1f1f1f] p-4 sm:p-5 xl:col-span-5">
        <p className="eyebrow mb-1">Your diagnosis</p>
        <h4 className="flex items-center gap-2 text-sm font-bold text-ink-900">
          <Target className="h-4 w-4 text-accent-teal" aria-hidden />
          이 세트의 편차, 무엇이 얼마나 클까요?
        </h4>
        <p className="mt-1.5 text-[11px] leading-5 text-slate-500">
          왼쪽 진단 자료만 보고 편차 종류와 상대 크기를 고르세요. 제출하면 정답과 자동 분류기 예측이 함께 공개됩니다.
        </p>

        <div className="mt-4">
          <p className="mb-1.5 text-[11px] font-semibold text-slate-600">1. 편차 종류</p>
          <div className="grid grid-cols-3 gap-2">
            {(['read', 'device', 'both'] as Mode[]).map((m) => (
              <button
                key={m}
                type="button"
                disabled={revealed}
                onClick={() => onDraftMode(m)}
                className={cn(
                  'rounded-xl border px-2 py-2.5 text-xs font-semibold transition disabled:cursor-not-allowed disabled:opacity-60',
                  draftMode === m ? 'border-transparent bg-accent-teal text-black' : 'border-white/[0.08] bg-[#1f1f1f] text-[#b3b3b3] hover:bg-[#2a2a2a] hover:text-white',
                )}
              >
                {BLIND_MODE_LABELS[m]}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4">
          <p className="mb-1.5 text-[11px] font-semibold text-slate-600">2. 상대 크기</p>
          <div className="grid grid-cols-3 gap-2">
            {(['low', 'medium', 'high'] as RelativeSize[]).map((s) => (
              <button
                key={s}
                type="button"
                disabled={revealed}
                onClick={() => onDraftSize(s)}
                className={cn(
                  'rounded-xl border px-2 py-2.5 text-[11px] font-semibold transition disabled:cursor-not-allowed disabled:opacity-60',
                  draftSize === s ? 'border-transparent bg-accent-teal text-black' : 'border-white/[0.08] bg-[#1f1f1f] text-[#b3b3b3] hover:bg-[#2a2a2a] hover:text-white',
                )}
              >
                {RELATIVE_SIZE_LABELS[s]}
              </button>
            ))}
          </div>
          <p className="mt-1.5 text-[10px] text-slate-400">low = 1~2% · medium = 5~10% · high = 20% (상대 표준편차)</p>
        </div>

        {!revealed ? (
          <button
            type="button"
            disabled={!draftMode || !draftSize}
            onClick={onSubmit}
            className="btn-teal mt-5 w-full justify-center !py-2.5 text-sm disabled:cursor-not-allowed disabled:opacity-40"
          >
            <CheckCircle2 className="h-4 w-4" aria-hidden /> 진단 제출하고 정답 보기
          </button>
        ) : (
          <div className="mt-5 space-y-3 animate-fadeUp">
            <div
              className={cn(
                'rounded-xl border px-3.5 py-3',
                guess && guess.mode === blindCase.true_mode && guess.size === blindCase.true_relative_size
                  ? 'border-teal-200 bg-teal-50'
                  : 'border-amber-200 bg-amber-50',
              )}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold text-slate-800">내 진단</span>
                <Badge tone={guess && guess.mode === blindCase.true_mode ? 'green' : 'red'}>
                  {guess && guess.mode === blindCase.true_mode ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                  종류 {guess && guess.mode === blindCase.true_mode ? '일치' : '불일치'}
                </Badge>
              </div>
              <p className="mt-1 text-sm font-semibold text-ink-900">
                {guess ? `${BLIND_MODE_LABELS[guess.mode]} · ${RELATIVE_SIZE_LABELS[guess.size]}` : '응답 없음'}
              </p>
              <div className="mt-2.5 border-t border-black/5 pt-2 text-xs leading-5 text-slate-700">
                <p>
                  <span className="font-semibold">정답:</span> {BLIND_MODE_LABELS[blindCase.true_mode]} · {smallLevel(blindCase.true_level_pct)} ·{' '}
                  {RELATIVE_SIZE_LABELS[blindCase.true_relative_size]}
                  <span className="ml-1 font-mono text-[10px] text-slate-400">({blindCase.true_condition_id})</span>
                </p>
                <p className="mt-1">
                  <span className="font-semibold">자동 분류기:</span> {BLIND_MODE_LABELS[blindCase.auto_predicted_mode]} ·{' '}
                  {smallLevel(blindCase.auto_predicted_level_pct)} · {RELATIVE_SIZE_LABELS[blindCase.auto_predicted_relative_size]}
                </p>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  <Badge tone={blindCase.auto_mode_correct ? 'green' : 'red'}>자동 종류 {blindCase.auto_mode_correct ? '일치' : '불일치'}</Badge>
                  <Badge tone={blindCase.auto_level_correct ? 'green' : 'red'}>자동 수준 {blindCase.auto_level_correct ? '일치' : '불일치'}</Badge>
                  <Badge tone={blindCase.auto_relative_size_correct ? 'green' : 'red'}>
                    자동 상대 크기 {blindCase.auto_relative_size_correct ? '일치' : '불일치'}
                  </Badge>
                </div>
              </div>
            </div>
            <p className="text-[10px] leading-4 text-slate-400">
              상대 크기 low는 1% 또는 2%, medium은 5% 또는 10%, high는 20%를 뜻합니다. 정확한 % 수준은 정답란에 표시됩니다.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

export function HealthScreen({ experiments }: HealthScreenProps) {
  const exp3 = experiments.exp3;
  const levels = useMemo(() => normalizeLevels(exp3.conditions.map((c) => c.level_pct)), [exp3.conditions]);
  const defaultCondition = exp3.conditions.find((c) => c.condition_id === exp3.default_condition) ?? exp3.conditions[0];
  const [mode, setMode] = useState<Mode>(defaultCondition.mode);
  const [level, setLevel] = useState<number>(defaultCondition.level_pct);

  const condition: Exp3Condition =
    exp3.conditions.find((c) => c.mode === mode && c.level_pct === level) ?? defaultCondition;
  const rec = condition.recommendation;
  const kappa = condition.kappa;
  const jm = condition.judgment_metrics;
  const vc = condition.percent_contribution;

  // Blind practice state
  const blind = experiments.blind;
  const [blindIdx, setBlindIdx] = useState(0);
  const [guesses, setGuesses] = useState<Record<number, BlindGuess>>({});
  const [revealed, setRevealed] = useState<Record<number, boolean>>({});
  const [draftMode, setDraftMode] = useState<Mode | null>(null);
  const [draftSize, setDraftSize] = useState<RelativeSize | null>(null);
  const blindCase = blind.cases[blindIdx] ?? blind.cases[0];
  const compared = Object.keys(revealed).length;

  const selectBlindCase = (idx: number) => {
    setBlindIdx(idx);
    const id = blind.cases[idx]?.case_id;
    const saved = id !== undefined ? guesses[id] : undefined;
    setDraftMode(saved?.mode ?? null);
    setDraftSize(saved?.size ?? null);
  };

  const submitBlindGuess = () => {
    if (!draftMode || !draftSize) return;
    setGuesses((prev) => ({ ...prev, [blindCase.case_id]: { mode: draftMode, size: draftSize } }));
    setRevealed((prev) => ({ ...prev, [blindCase.case_id]: true }));
  };

  const resetBlind = () => {
    setGuesses({});
    setRevealed({});
    setBlindIdx(0);
    setDraftMode(null);
    setDraftSize(null);
  };

  const varianceRows = [
    {
      key: 'image',
      label: '사진(이미지) 간',
      color: VARIANCE_COLORS.image,
      variance: condition.variance_components.image,
      sigma: condition.sigma.image,
      share: vc.image,
      desc: '숫자 그림 자체가 얼마나 어려운지',
      inGauge: false,
    },
    {
      key: 'chip',
      label: '칩 간',
      color: VARIANCE_COLORS.chip,
      variance: condition.variance_components.chip,
      sigma: condition.sigma.chip,
      share: vc.chip,
      desc: '칩을 만들 때 셀마다 고정된 전도도 오프셋',
      inGauge: true,
    },
    {
      key: 'interaction',
      label: '칩 × 사진 상호작용',
      color: VARIANCE_COLORS.interaction,
      variance: condition.variance_components.interaction,
      sigma: condition.sigma.interaction,
      share: vc.interaction,
      desc: '특정 칩이 특정 사진에서 유난히 다른 반응',
      inGauge: true,
    },
    {
      key: 'repeat',
      label: '반복(읽기)',
      color: VARIANCE_COLORS.repeat,
      variance: condition.variance_components.repeat,
      sigma: condition.sigma.repeat,
      share: vc.repeat,
      desc: '같은 칩, 같은 사진을 다시 읽을 때의 새 잡음',
      inGauge: true,
    },
  ];

  const gaugeShares = [
    { key: 'repeat', label: '반복 읽기', share: condition.shares_of_gauge.repeat, sigma: condition.sigma.repeat, color: VARIANCE_COLORS.repeat },
    { key: 'chip', label: '칩 간', share: condition.shares_of_gauge.chip, sigma: condition.sigma.chip, color: VARIANCE_COLORS.chip },
    { key: 'interaction', label: '칩 × 사진 상호작용', share: condition.shares_of_gauge.interaction, sigma: condition.sigma.interaction, color: VARIANCE_COLORS.interaction },
  ];

  const gaugeClass =
    condition.percent_study_variation_gauge < 10 ? 'teal' : condition.percent_study_variation_gauge < 30 ? 'amber' : 'red';
  const strategy = (key: string) => METHOD_LABELS[key] ?? METHOD_SHORT[key] ?? key;

  return (
    <div className="space-y-6">
      <SectionTitle
        eyebrow="04 · AI chip health check"
        title="AI 칩 건강검진 — 판정 불안정성 진단"
        description="검증 이미지 30장 × 가상 칩 10개 × 반복 5회 = 1,500회 판정 여유를 균형 이원 확률효과 ANOVA로 분해합니다. 변동이 읽기에서 오는지, 칩 간 차이에서 오는지 진단하고 같은 조건의 실험 2 근거로 대응 전략을 제안합니다."
        right={
          <div className="flex flex-wrap gap-2">
            <Badge tone="slate">30장 × 10칩 × 5회</Badge>
            <Badge tone="teal">Gauge R&amp;R · κ · 자동 진단</Badge>
          </div>
        }
      />

      <ModeLevelSelector mode={mode} level={level} levels={levels} onModeChange={setMode} onLevelChange={setLevel} />

      {/* KPI row */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        <StatCard
          label="Gauge R&R (% of total)"
          value={condition.percent_study_variation_gauge.toFixed(1)}
          unit="%"
          tone={gaugeClass === 'red' ? 'red' : gaugeClass === 'amber' ? 'amber' : 'teal'}
          hint={`100·σ_gauge/σ_total (AIAG 참고 방식) · Gauge 분산 기여 ${condition.percent_contribution.gauge.toFixed(1)}%`}
        />
        <StatCard
          label="반복성 σ_repeat"
          value={condition.sigma.repeat.toFixed(3)}
          tone="teal"
          hint="같은 칩에서 반복 읽기 때 생기는 판정 여유의 표준편차"
        />
        <StatCard
          label="칩 관련 σ"
          value={condition.sigma.chip_related.toFixed(3)}
          tone="amber"
          hint="√(σ²_칩 + σ²_상호작용). 칩이 바뀔 때 생기는 변동"
        />
        <StatCard
          label="판정 능력 지수 SNR"
          value={condition.capability_index_snr !== null ? condition.capability_index_snr.toFixed(2) : '—'}
          tone="blue"
          hint={
            condition.distinct_categories_ndc !== null
              ? `σ_image / σ_gauge (프로젝트 정의) · ndc ${condition.distinct_categories_ndc.toFixed(1)}`
              : 'Gauge 분산이 0이라 비율 정의 불가'
          }
        />
        <StatCard
          label="반복 뒤집힘"
          value={pct(jm.flip_rate_within_chip, 1)}
          tone={jm.flip_rate_within_chip === 0 ? 'teal' : jm.flip_rate_within_chip >= 0.2 ? 'red' : 'amber'}
          hint="이미지×칩 300개 셀 중 5회 판정이 모두 같지 않은 비율"
        />
        <StatCard
          label="칩 불일치"
          value={pct(jm.chip_disagreement_rate_chip_majority, 1)}
          tone={jm.chip_disagreement_rate_chip_majority === 0 ? 'teal' : jm.chip_disagreement_rate_chip_majority >= 0.2 ? 'red' : 'amber'}
          hint="30장 중 10개 칩의 다수결 판정이 모두 같지 않은 이미지 비율"
        />
      </div>

      {/* Variance decomposition + Gauge shares */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <Card className="p-5 sm:p-6 xl:col-span-7">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <p className="eyebrow mb-1">Variance decomposition</p>
              <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
                <BarChart3 className="h-4 w-4 text-accent-teal" aria-hidden />
                판정 여유의 분산을 네 성분으로 나누기
              </h3>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                관측값 = 판정 여유(소프트맥스 1등 − 2등). 균형 이원 확률효과 ANOVA, 음의 분산 추정은 0으로 절단합니다.
              </p>
            </div>
            <Badge tone="slate">{condition.condition_id}</Badge>
          </div>

          <div className="mt-5 flex h-6 w-full overflow-hidden rounded-full bg-slate-100">
            {varianceRows.map((row) =>
              row.share > 0 ? (
                <div
                  key={row.key}
                  className="h-full transition-all"
                  style={{ width: `${row.share}%`, backgroundColor: row.color }}
                  title={`${row.label} ${row.share.toFixed(1)}%`}
                />
              ) : null,
            )}
          </div>
          <div className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1.5">
            {varianceRows.map((row) => (
              <span key={row.key} className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: row.color }} />
                {row.label} <span className="num text-slate-700">{row.share.toFixed(1)}%</span>
              </span>
            ))}
          </div>

          <div className="mt-5 overflow-x-auto rounded-xl border border-slate-200">
            <table className="w-full min-w-[560px] text-left text-xs">
              <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-3.5 py-2.5 font-semibold">성분</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">분산 σ²</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">표준편차 σ</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">전체 기여</th>
                  <th className="px-3.5 py-2.5 font-semibold">의미</th>
                </tr>
              </thead>
              <tbody>
                {varianceRows.map((row) => (
                  <tr key={row.key} className="border-t border-slate-100">
                    <td className="px-3.5 py-2.5">
                      <span className="flex items-center gap-2 font-semibold text-slate-800">
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: row.color }} />
                        {row.label}
                        {row.inGauge && <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[9px] font-semibold text-slate-500">Gauge</span>}
                      </span>
                    </td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">
                      {row.variance < 1e-10 ? '0.0000' : row.variance.toFixed(4)}
                    </td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{row.sigma.toFixed(4)}</td>
                    <td className="num px-3.5 py-2.5 text-right font-semibold text-ink-900">{row.share.toFixed(1)}%</td>
                    <td className="px-3.5 py-2.5 text-[11px] leading-4 text-slate-500">{row.desc}</td>
                  </tr>
                ))}
                <tr className="border-t border-slate-200 bg-slate-50/70">
                  <td className="px-3.5 py-2.5 font-semibold text-slate-700">Gauge 합계 (칩 + 상호작용 + 반복)</td>
                  <td className="num px-3.5 py-2.5 text-right text-slate-600">
                    {condition.variance_components.gauge < 1e-10 ? '0.0000' : condition.variance_components.gauge.toFixed(4)}
                  </td>
                  <td className="num px-3.5 py-2.5 text-right text-slate-600">{condition.sigma.gauge.toFixed(4)}</td>
                  <td className="num px-3.5 py-2.5 text-right font-semibold text-ink-900">
                    {condition.percent_contribution.gauge.toFixed(1)}%
                  </td>
                  <td className="px-3.5 py-2.5 text-[11px] text-slate-500">
                    분산 기여 · %GRR = {condition.percent_study_variation_gauge.toFixed(1)}% (100·σ_gauge / σ_total)
                  </td>
                </tr>
                <tr className="border-t border-slate-100">
                  <td className="px-3.5 py-2.5 font-semibold text-slate-700">전체 (사진 + Gauge)</td>
                  <td className="num px-3.5 py-2.5 text-right text-slate-600">
                    {condition.variance_components.total < 1e-10 ? '0.0000' : condition.variance_components.total.toFixed(4)}
                  </td>
                  <td className="num px-3.5 py-2.5 text-right text-slate-600">{condition.sigma.total.toFixed(4)}</td>
                  <td className="num px-3.5 py-2.5 text-right text-slate-600">100.0%</td>
                  <td className="px-3.5 py-2.5 text-[11px] text-slate-500">판정 여유 전체 평균 {condition.grand_mean_margin.toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
            <span>
              풀링 첫 읽기 정확도 <b className="num text-slate-700">{pct(jm.pooled_first_read_accuracy, 1)}</b> · 칩 다수결 정확도{' '}
              <b className="num text-slate-700">{pct(jm.pooled_chip_majority_accuracy, 1)}</b>
            </span>
            {condition.negative_raw_estimates.length > 0 ? (
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1 font-medium text-amber-800">
                <AlertTriangle className="h-3.5 w-3.5" aria-hidden />
                음의 추정을 0으로 절단: {condition.negative_raw_estimates.join(', ')}
              </span>
            ) : (
              <span className="font-mono text-[10px] text-slate-400">{exp3.selection && 'Gauge R&R · balanced two-way random-effects ANOVA'}</span>
            )}
          </div>
        </Card>

        <Card className="p-5 sm:p-6 xl:col-span-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="eyebrow mb-1">Gauge composition & diagnosis</p>
              <h3 className="text-[18px] font-semibold leading-[1.3] text-ink-900">Gauge 변동은 어디서 오는가</h3>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                Gauge 안에서 각 성분이 차지하는 비중입니다. 칩 관련 = 칩 간 + 칩×사진 상호작용.
              </p>
            </div>
            <Badge tone={diagnosisTone(rec.diagnosis)}>{rec.diagnosis_ko}</Badge>
          </div>

          <div className="mt-5">
            <div className="flex h-4 w-full overflow-hidden rounded-full bg-slate-100">
              {gaugeShares.map((s) =>
                s.share > 0 ? (
                  <div
                    key={s.key}
                    className="h-full"
                    style={{ width: `${s.share * 100}%`, backgroundColor: s.color }}
                    title={`${s.label} ${pct(s.share, 1)}`}
                  />
                ) : null,
              )}
            </div>
            <div className="mt-4 space-y-3">
              {gaugeShares.map((s) => (
                <div key={s.key}>
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="flex items-center gap-2 font-medium text-slate-700">
                      <span className="h-2 w-2 rounded-full" style={{ backgroundColor: s.color }} />
                      {s.label}
                      <span className="font-mono text-[10px] text-slate-400">σ {s.sigma.toFixed(3)}</span>
                    </span>
                    <span className="num font-semibold text-ink-900">{pct(s.share, 1)}</span>
                  </div>
                  <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-slate-100">
                    <div className="h-full rounded-full" style={{ width: `${s.share * 100}%`, backgroundColor: s.color }} />
                  </div>
                </div>
              ))}
              <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-xs">
                <span className="font-semibold text-slate-700">칩 관련 합계 (칩 + 상호작용)</span>
                <span className="num font-semibold text-ink-900">{pct(condition.shares_of_gauge.chip_related, 1)}</span>
              </div>
            </div>
          </div>

          <div className="mt-5 rounded-2xl border border-slate-200 bg-gradient-to-b from-slate-50 to-[#181818] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold text-slate-800">자동 진단</span>
              <span className="font-mono text-[10px] text-slate-400">{rec.diagnosis}</span>
            </div>
            <p className="mt-1.5 text-sm font-semibold leading-6 text-ink-900">{rec.diagnosis_summary_ko}</p>
            <p className="mt-1.5 text-xs leading-5 text-slate-600">{rec.rationale_ko}</p>
            <div className="mt-3 grid grid-cols-3 gap-2 text-center">
              <div className="rounded-lg border border-slate-200 bg-[#1f1f1f] px-2 py-2">
                <p className="text-[9px] text-slate-400">무시 기준</p>
                <p className="num mt-0.5 text-xs font-semibold text-slate-700">&lt; {rec.thresholds_used.gauge_pct_significance}%</p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-[#1f1f1f] px-2 py-2">
                <p className="text-[9px] text-slate-400">우세 기준</p>
                <p className="num mt-0.5 text-xs font-semibold text-slate-700">≥ {pct(rec.thresholds_used.dominant_share, 0)}</p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-[#1f1f1f] px-2 py-2">
                <p className="text-[9px] text-slate-400">혼합 기준</p>
                <p className="num mt-0.5 text-xs font-semibold text-slate-700">둘 다 ≥ {pct(rec.thresholds_used.mixed_share, 0)}</p>
              </div>
            </div>
            <p className="mt-2.5 text-[10px] leading-4 text-slate-400">
              분류 규칙: Gauge 분산이 전체의 10% 미만이고 반복 뒤집힘·칩 불일치가 모두 0이면 안정. 반복 비중 ≥ 60%이면 읽기 우세, 칩 관련 ≥ 60%이면 칩 간 우세,
              둘 다 ≥ 25%이면서 어느 쪽도 60% 미만이면 혼합.
            </p>
          </div>

          <div className="mt-3 space-y-1 text-[11px] text-slate-500">
            <p>· Gauge R&R(총분산) = {condition.percent_study_variation_gauge.toFixed(1)}% (100·σ_gauge/σ_total) · Gauge 분산 기여 = {condition.percent_contribution.gauge.toFixed(1)}%</p>
            <p>· ndc = {condition.distinct_categories_ndc !== null ? condition.distinct_categories_ndc.toFixed(1) : '정의 불가'} · SNR = {condition.capability_index_snr !== null ? condition.capability_index_snr.toFixed(2) : '정의 불가'}</p>
            <p>· 워크숍/인증 기준이 아닌 프로젝트 내부 발견적 기준입니다.</p>
          </div>
        </Card>
      </div>

      {/* Kappa */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Agreement metrics</p>
            <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
              <Scale className="h-4 w-4 text-accent-teal" aria-hidden />
              판정 일치도 — Cohen&apos;s κ · Fleiss&apos; κ
            </h3>
            <p className="mt-1 text-xs leading-5 text-slate-500">
              우연히 일치할 수 있는 부분을 보정한 일치도입니다. 1에 가까울수록 일치, 0은 우연 수준, 음수는 우연보다 나쁜 일치입니다.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-[11px]">
            <Badge tone="green">≥ 0.80 거의 완전</Badge>
            <Badge tone="teal">0.60–0.79 상당</Badge>
            <Badge tone="amber">0.40–0.59 보통</Badge>
            <Badge tone="red">&lt; 0.40 약함</Badge>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <KappaCard
            title="같은 칩 반복 간 일치"
            subtitle="Fleiss' κ 평균 — 칩마다 30장 × 5회 반복, 10개 칩 평균"
            kappa={kappa.within_chip.mean_fleiss_kappa}
            interpretation={kappa.within_chip.mean_fleiss_kappa !== null ? kappa.within_chip.interpretation_ko : null}
            detail={
              kappa.within_chip.mean_fleiss_kappa !== null
                ? `칩별 κ 범위 ${fmtKappa(kappa.within_chip.min_chip_kappa)} ~ ${fmtKappa(kappa.within_chip.max_chip_kappa)} · 정의된 칩 ${kappa.within_chip.n_chips_defined}/10`
                : '모든 반복 판정이 같아 κ가 정의되지 않습니다(1에 해당).'
            }
          />
          <KappaCard
            title="칩 간 일치 — Fleiss"
            subtitle="이미지 30개 × 평가자 10칩(다수결 라벨)"
            kappa={kappa.between_chip.fleiss_kappa.kappa}
            interpretation={kappa.between_chip.fleiss_kappa.kappa !== null ? kappa.between_chip.fleiss_kappa.interpretation_ko ?? null : null}
            detail={
              kappa.between_chip.fleiss_kappa.kappa !== null
                ? `관측 일치 p̄ ${pct(kappa.between_chip.fleiss_kappa.p_bar ?? null, 1)} · 우연 일치 p̄e ${pct(kappa.between_chip.fleiss_kappa.p_e ?? null, 1)}`
                : '모든 칩의 다수결이 같아 κ가 정의되지 않습니다.'
            }
          />
          <KappaCard
            title="칩 간 쌍별 일치 — Cohen"
            subtitle="45개 칩 쌍 각각의 Cohen's κ 평균"
            kappa={kappa.between_chip.pairwise_cohen.kappa}
            interpretation={kappa.between_chip.pairwise_cohen.kappa !== null ? kappa.between_chip.pairwise_cohen.interpretation_ko ?? null : null}
            detail={
              kappa.between_chip.pairwise_cohen.kappa !== null
                ? `쌍별 κ 범위 ${fmtKappa(kappa.between_chip.pairwise_cohen.min_kappa)} ~ ${fmtKappa(kappa.between_chip.pairwise_cohen.max_kappa)} · 평균 원시 일치 ${pct(kappa.between_chip.pairwise_cohen.mean_raw_agreement, 1)}`
                : '정의된 칩 쌍이 없습니다.'
            }
          />
          <KappaCard
            title="정답 대비 일치 — Cohen"
            subtitle="칩별 다수결 판정과 실제 정답의 일치, 10개 칩 평균"
            kappa={kappa.against_truth.mean_cohen_kappa}
            interpretation={kappa.against_truth.mean_cohen_kappa !== null ? '정답 대비' : null}
            detail={`칩별 κ 범위 ${fmtKappa(kappa.against_truth.min_chip_kappa)} ~ ${fmtKappa(kappa.against_truth.max_chip_kappa)} · 풀링 다수결 정확도 ${pct(kappa.against_truth.pooled_majority_accuracy, 1)}`}
          />
        </div>

        <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50/70 p-4">
          <p className="mb-1.5 flex items-center gap-1.5 text-xs font-bold text-slate-700">
            <AlertTriangle className="h-3.5 w-3.5 text-slate-400" aria-hidden /> κ 해석 시 주의
          </p>
          <ul className="grid grid-cols-1 gap-x-6 gap-y-1.5 text-[11px] leading-5 text-slate-500 lg:grid-cols-2">
            {exp3.kappa_limitations.map((item) => (
              <li key={item} className="flex gap-2">
                <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-slate-400" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>
      </Card>

      {/* Recommendation */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Diagnosis → action</p>
            <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
              <Lightbulb className="h-4 w-4 text-accent-teal" aria-hidden />
              진단에 따른 대응 권고
            </h3>
            <p className="mt-1 text-xs leading-5 text-slate-500">
              성분 비율 기반 진단과 같은 조건의 실험 2 실제 비교를 함께 제시합니다. 근거가 약하면 1차 권고를 무조건 채택하지 않습니다.
            </p>
          </div>
          <Badge tone={diagnosisTone(rec.diagnosis)}>{MODE_LABELS[condition.mode]} {smallLevel(condition.level_pct)} · {rec.diagnosis_ko}</Badge>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4 sm:p-5 xl:col-span-5">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-400">진단 요약</p>
                <p className="mt-1 text-base font-bold leading-6 text-ink-900">{rec.diagnosis_summary_ko}</p>
              </div>
              <Badge tone={diagnosisTone(rec.diagnosis)}>{rec.diagnosis_ko}</Badge>
            </div>
            <p className="mt-2.5 text-xs leading-6 text-slate-600">{rec.rationale_ko}</p>

            <div className="mt-4 rounded-xl border border-white/[0.06] bg-[#1f1f1f] p-4">
              <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-400">1차 권고 전략</p>
              <p className="mt-1.5 text-xl font-bold text-ink-900">{strategy(rec.recommended_primary)}</p>
              <p className="mt-1 font-mono text-[10px] text-slate-400">{rec.recommended_primary}</p>
              {rec.candidate_methods.length > 0 ? (
                <div className="mt-3">
                  <p className="mb-1.5 text-[10px] font-semibold text-slate-400">함께 비교할 후보</p>
                  <div className="flex flex-wrap gap-1.5">
                    {rec.candidate_methods.map((m) => (
                      <Badge key={m} tone="slate">
                        {METHOD_LABELS[m] ?? m}
                      </Badge>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="mt-3 text-xs leading-5 text-slate-500">추가 해결책이 필요하지 않다고 진단되었습니다. 다른 전략을 억지로 권하지 않습니다.</p>
              )}
            </div>

            <div className="mt-3 grid grid-cols-2 gap-2 text-[11px]">
              <div className="rounded-lg border border-slate-200 bg-[#1f1f1f] px-3 py-2">
                <p className="text-slate-400">Gauge 분산 기여 (전체)</p>
                <p className="num mt-0.5 font-semibold text-slate-800">{rec.gauge_pct_of_total.toFixed(1)}%</p>
              </div>
              <div className="rounded-lg border border-slate-200 bg-[#1f1f1f] px-3 py-2">
                <p className="text-slate-400">Gauge 안 반복 비중</p>
                <p className="num mt-0.5 font-semibold text-slate-800">{pct(rec.shares_of_gauge.repeat, 1)}</p>
              </div>
            </div>
          </div>

          <div className="min-w-0 xl:col-span-7">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-slate-400">실험 2 같은 조건 근거</p>
                <h4 className="mt-0.5 flex items-center gap-2 text-sm font-bold text-ink-900">
                  <ClipboardCheck className="h-4 w-4 text-accent-teal" aria-hidden />
                  실제 판정 시뮬레이션 비교 {rec.evidence_condition ? `(${rec.evidence_condition})` : ''}
                </h4>
              </div>
              {rec.evidence_supports_primary === null ? (
                <Badge tone="slate"><Target className="h-3 w-3" /> 비교 대상 없음</Badge>
              ) : rec.evidence_supports_primary ? (
                <Badge tone="green"><CheckCircle2 className="h-3 w-3" /> 실험 2 근거가 1차 권고 뒷받침</Badge>
              ) : (
                <Badge tone="amber"><AlertTriangle className="h-3 w-3" /> 실험 2 근거 약함 — 후보 추가 비교</Badge>
              )}
            </div>

            {rec.evidence.length > 0 ? (
              <>
                <div className="mt-3 overflow-x-auto rounded-xl border border-slate-200">
                  <table className="w-full min-w-[620px] text-left text-xs">
                    <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-400">
                      <tr>
                        <th className="px-3 py-2.5 font-semibold">전략</th>
                        <th className="px-3 py-2.5 text-right font-semibold">정확도</th>
                        <th className="px-3 py-2.5 text-right font-semibold">정확도 이득</th>
                        <th className="px-3 py-2.5 text-right font-semibold">뒤집힘 감소</th>
                        <th className="px-3 py-2.5 text-right font-semibold">평균 읽기</th>
                        <th className="px-3 py-2.5 text-right font-semibold">칩 불일치</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rec.evidence.map((e) => (
                        <tr key={e.method} className="border-t border-slate-100">
                          <td className="px-3 py-2.5">
                            <span className="font-semibold text-slate-800">{strategy(e.method)}</span>
                            <span className="ml-1.5 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[9px] text-slate-400">{e.method}</span>
                          </td>
                          <td className="num px-3 py-2.5 text-right">
                            <span className="font-semibold text-ink-900">{pct(e.accuracy, 1)}</span>
                            <span className="block text-[10px] text-slate-400">기준 {pct(e.baseline_accuracy, 1)}</span>
                          </td>
                          <td className={cn('num px-3 py-2.5 text-right font-semibold', e.accuracy_gain_pp >= 0 ? 'text-teal-700' : 'text-rose-600')}>
                            {signedPp(e.accuracy_gain_pp)}
                          </td>
                          <td className="num px-3 py-2.5 text-right">
                            <span className={cn('font-semibold', e.flip_reduction_pp > 0 ? 'text-teal-700' : 'text-slate-500')}>
                              {signedPp(e.flip_reduction_pp)}
                            </span>
                            <span className="block text-[10px] text-slate-400">뒤집힘 {pct(e.flip_rate, 1)}</span>
                          </td>
                          <td className="num px-3 py-2.5 text-right">
                            <span className="font-semibold text-slate-800">{e.mean_reads.toFixed(2)}회</span>
                            <span className="block text-[10px] text-slate-400">기준 {e.baseline_mean_reads.toFixed(1)}회</span>
                          </td>
                          <td className="num px-3 py-2.5 text-right">
                            <span className="font-semibold text-slate-800">{pct(e.chip_disagreement_rate, 1)}</span>
                            <span className="block text-[10px] text-slate-400">기준 {pct(e.baseline_chip_disagreement_rate, 1)}</span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="mt-2.5 text-[11px] leading-5 text-slate-500">
                  기준은 {rec.evidence[0] ? strategy(rec.evidence[0].baseline) : '고정 1회'}입니다. 뒤집힘 감소는 양수(+)일 때 줄었다는 뜻입니다. {rec.evidence_note_ko}
                </p>
              </>
            ) : (
              <div className="mt-3 rounded-xl border border-dashed border-slate-200 bg-slate-50/60 px-4 py-6 text-center">
                <p className="text-sm font-semibold text-slate-700">추가 해결책 비교가 필요하지 않은 조건입니다</p>
                <p className="mx-auto mt-1.5 max-w-md text-xs leading-5 text-slate-500">{rec.evidence_note_ko}</p>
              </div>
            )}

            <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 text-[11px] leading-5 text-slate-500">
              <p><span className="font-semibold text-slate-700">채택 규칙:</span> {rec.adoption_rule_ko}</p>
              <p className="mt-1"><span className="font-semibold text-slate-700">면책:</span> {rec.disclaimer_ko}</p>
            </div>
          </div>
        </div>
      </Card>

      {/* Difficulty breakdown */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Breakdown by clean margin</p>
            <h3 className="text-[18px] font-semibold leading-[1.3] text-ink-900">난이도별 판정 안정성</h3>
            <p className="mt-1 text-xs leading-5 text-slate-500">
              기준 모델의 clean 판정 여유 순으로 나눈 검증 이미지 30장(난이도별 10장)입니다. 어려운 이미지에서 어떤 지표가 무너지는지 봅니다.
            </p>
          </div>
          <Badge tone="slate">난이도별 10장</Badge>
        </div>
        <div className="mt-4 overflow-x-auto rounded-xl border border-slate-200">
          <table className="w-full min-w-[760px] text-left text-xs">
            <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-3.5 py-2.5 font-semibold">난이도</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">이미지 수</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">첫 읽기 정확도</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">5회 다수결 정확도</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">반복 뒤집힘</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">칩 불일치</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">평균 판정 여유</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">반복 여유 SD</th>
              </tr>
            </thead>
            <tbody>
              {(['easy', 'normal', 'hard'] as Difficulty[]).map((diff) => {
                const row = condition.difficulty_breakdown[diff];
                return (
                  <tr key={diff} className={cn('border-t border-slate-100', diff === 'hard' && 'bg-amber-50/40')}>
                    <td className="px-3.5 py-2.5">
                      <Badge tone={diff === 'easy' ? 'green' : diff === 'normal' ? 'amber' : 'red'}>{DIFFICULTY_LABELS[diff]}</Badge>
                    </td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{row.n_images}</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{pct(row.first_read_accuracy, 1)}</td>
                    <td className="num px-3.5 py-2.5 text-right font-semibold text-ink-900">{pct(row.majority_accuracy, 1)}</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{pct(row.flip_rate_within_chip, 1)}</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{pct(row.chip_disagreement_rate, 1)}</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{row.mean_margin.toFixed(3)}</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{row.repeat_margin_sd_pooled.toFixed(3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[11px] text-slate-500">
          <span>· 반복 뒤집힘: 이미지×칩 셀에서 5회 판정이 모두 같지 않은 비율</span>
          <span>· 칩 불일치: 이미지에서 10개 칩 다수결이 모두 같지 않은 비율</span>
          <span>· 다수결 동점은 가장 작은 숫자로 처리</span>
        </div>
      </Card>

      {/* Blind practice */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Blind diagnosis practice</p>
            <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
              <EyeOff className="h-4 w-4 text-accent-teal" aria-hidden />
              블라인드 진단 연습 — 진단 자료만 보고 맞혀 보기
            </h3>
            <p className="mt-1 max-w-3xl text-xs leading-5 text-slate-500">
              숨겨진 조건 5세트의 진단 지표만 보고 편차 종류와 상대 크기를 추정합니다. 실제 답과 자동 분류기 예측은 제출 후에 공개됩니다.
            </p>
          </div>
          <div className="flex shrink-0 flex-wrap gap-2">
            <Badge tone="teal">자동 분류기 종류 {pct(blind.accuracy_mode, 0)}</Badge>
            <Badge tone="teal">상대 크기 {pct(blind.accuracy_relative_size, 0)}</Badge>
            <Badge tone="slate">진행 {compared} / {blind.n_cases}</Badge>
          </div>
        </div>

        <InfoNote tone="amber" title="사람 블라인드 테스트는 아직 수행되지 않았습니다" className="mt-4">
          자동 분류 정확도 {pct(blind.accuracy_mode, 0)}({blind.n_cases}세트)는 진단 파이프라인의 최소 점검 결과입니다. 참조 격자와 같은 30장 이미지·같은 기준 모델을
          사용하므로 독립적인 외부 검증이 아닙니다. {blind.human_blind_test.note}
        </InfoNote>

        <div className="mt-4 flex flex-wrap items-center gap-2">
          {blind.cases.map((c, idx) => {
            const done = Boolean(revealed[c.case_id]);
            const active = idx === blindIdx;
            return (
              <button
                key={c.case_id}
                type="button"
                onClick={() => selectBlindCase(idx)}
                className={cn(
                  'inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-semibold transition',
                  active
                    ? 'border-transparent bg-accent-teal text-black shadow-sm'
                    : 'border-white/[0.08] bg-[#1f1f1f] text-[#b3b3b3] hover:bg-[#2a2a2a] hover:text-white',
                )}
              >
                세트 {c.case_id}
                {done ? (
                  <CheckCircle2 className={cn('h-3.5 w-3.5', active ? 'text-black' : 'text-teal-600')} aria-hidden />
                ) : (
                  <span className={cn('h-1.5 w-1.5 rounded-full', active ? 'bg-black' : 'bg-slate-300')} />
                )}
              </button>
            );
          })}
          <div className="flex flex-wrap gap-2 sm:ml-auto">
            <button
              type="button"
              onClick={() => selectBlindCase((blindIdx + 1) % blind.cases.length)}
              className="btn-secondary !px-3 !py-2 text-xs"
            >
              다음 세트
            </button>
            <button type="button" onClick={resetBlind} className="btn-ghost !px-3 !py-2 text-xs">
              <RotateCcw className="h-3.5 w-3.5" aria-hidden /> 기록 초기화
            </button>
          </div>
        </div>

        <BlindCasePanel
          key={blindCase.case_id}
          blindCase={blindCase}
          guess={guesses[blindCase.case_id]}
          revealed={Boolean(revealed[blindCase.case_id])}
          draftMode={draftMode}
          draftSize={draftSize}
          onDraftMode={setDraftMode}
          onDraftSize={setDraftSize}
          onSubmit={submitBlindGuess}
        />

        <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50/70 p-4">
          <p className="mb-1.5 text-xs font-bold text-slate-700">블라인드 검증의 한계</p>
          <ul className="space-y-1 text-[11px] leading-5 text-slate-500">
            {blind.limitations.map((item) => (
              <li key={item} className="flex gap-2">
                <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-slate-400" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>
      </Card>

      <InfoNote tone="slate" title="이 화면 수치의 출처">
        모든 수치는 Python 연구 엔진이 생성한 <span className="font-mono">experiments.json</span>의 실험 3(exp3)과 블라인드 분석(blind)입니다. 판정 여유는
        각 읽기의 소프트맥스 1등 확률 − 2등 확률이며, Gauge R&amp;R과 κ는 이 값에서 계산합니다. 가상 멤리스터 모델의 시뮬레이션이며 실제 칩 측정이나
        인증된 측정 시스템 분석이 아닙니다.
      </InfoNote>
    </div>
  );
}
