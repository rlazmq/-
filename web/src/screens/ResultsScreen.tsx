import { useMemo, useState, type ReactNode } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Clock,
  FlaskConical,
  Layers,
  ShieldCheck,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Badge,
  Card,
  ChartTooltip,
  InfoNote,
  LegendDots,
  ModeLevelSelector,
  SectionTitle,
  type Tone,
} from '../components/ui';
import {
  cn,
  DIFFICULTY_LABELS,
  METHOD_COLORS,
  METHOD_LABELS,
  METHOD_SHORT,
  MODE_COLORS,
  MODE_LABELS,
  normalizeLevels,
  pct,
  signedPp,
  smallLevel,
} from '../lib/format';
import type {
  Exp1Condition,
  Exp2Condition,
  Exp3Condition,
  Exp4Condition,
  ExperimentsFile,
  ManifestFile,
  MethodMetrics,
  Mode,
} from '../lib/types';

interface ResultsScreenProps {
  experiments: ExperimentsFile;
  manifest: ManifestFile;
}

function diagnosisTone(diagnosis: string): Tone {
  if (diagnosis === 'stable') return 'green';
  if (diagnosis === 'read_dominant') return 'blue';
  if (diagnosis === 'chip_dominant') return 'amber';
  return 'violet';
}

function fmtKappa(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value.toFixed(3);
}

function HeadlineCard({
  label,
  value,
  hint,
  accent,
}: {
  label: string;
  value: ReactNode;
  hint: ReactNode;
  accent: string;
}) {
  return (
    <div className="card relative overflow-hidden p-4 sm:p-5">
      <span className={cn('absolute inset-y-0 left-0 w-1', accent)} aria-hidden />
      <p className="text-[11px] font-semibold text-slate-500">{label}</p>
      <p className="num mt-2 text-[26px] font-semibold leading-none tracking-tight text-ink-900">{value}</p>
      <div className="mt-2.5 text-[11px] leading-5 text-slate-500">{hint}</div>
    </div>
  );
}

function ChartHeader({
  eyebrow,
  title,
  desc,
  right,
}: {
  eyebrow: string;
  title: string;
  desc?: string;
  right?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
      <div>
        <p className="eyebrow mb-1">{eyebrow}</p>
        <h3 className="text-[18px] font-semibold leading-[1.3] text-ink-900">{title}</h3>
        {desc && <p className="mt-1 text-xs leading-5 text-slate-500">{desc}</p>}
      </div>
      {right && <div className="shrink-0">{right}</div>}
    </div>
  );
}

const EXP2_LINE_METHODS = ['fixed_1', 'adaptive', 'variation_aware', 'variation_aware_fixed_3'];
const EXP4_LINE_METHODS = ['fixed_1', 'adaptive_tuned', 'three_sigma'];

export function ResultsScreen({ experiments, manifest }: ResultsScreenProps) {
  const { exp1, exp2, exp3, exp4, exp5, blind } = experiments;
  const tm = manifest.test_metrics;

  const exp1Levels = useMemo(() => normalizeLevels(exp1.conditions.map((c) => c.level_pct)), [exp1.conditions]);
  const exp2Levels = useMemo(() => normalizeLevels(exp2.conditions.map((c) => c.level_pct)), [exp2.conditions]);
  const exp4Levels = useMemo(() => normalizeLevels(exp4.conditions.map((c) => c.level_pct)), [exp4.conditions]);

  const [exp2Mode, setExp2Mode] = useState<Mode>('both');
  const [exp2Level, setExp2Level] = useState(5);
  const [exp4Mode, setExp4Mode] = useState<Mode>('both');
  const [exp4Level, setExp4Level] = useState(5);

  // ---------- Experiment 1 ----------
  const exp1At = (mode: Mode, level: number) => exp1.conditions.find((c) => c.mode === mode && c.level_pct === level);
  const read5 = exp1.conditions.find((c) => c.condition_id === 'read_5') ?? exp1.conditions[0];
  const device5 = exp1.conditions.find((c) => c.condition_id === 'device_5') ?? exp1.conditions[0];
  const both5Exp1 = exp1.conditions.find((c) => c.condition_id === 'both_5') ?? exp1.conditions[0];

  const exp1AccuracyData = exp1Levels.map((l) => ({
    levelLabel: smallLevel(l),
    read: exp1At('read', l)?.accuracy_read_mean ?? 0,
    device: exp1At('device', l)?.accuracy_read_mean ?? 0,
    both: exp1At('both', l)?.accuracy_read_mean ?? 0,
  }));
  const exp1FlipData = exp1Levels.map((l) => ({
    levelLabel: smallLevel(l),
    read: exp1At('read', l)?.flip_rate ?? 0,
    device: exp1At('device', l)?.flip_rate ?? 0,
    both: exp1At('both', l)?.flip_rate ?? 0,
  }));

  // ---------- Experiment 2 ----------
  const exp2At = (mode: Mode, level: number): Exp2Condition | undefined =>
    exp2.conditions.find((c) => c.mode === mode && c.level_pct === level);
  const exp2Cond = exp2At(exp2Mode, exp2Level) ?? exp2.conditions[0];
  const exp2LineData = exp2Levels.map((l) => {
    const c = exp2At(exp2Mode, l);
    const row: Record<string, number | string> = { levelLabel: smallLevel(l) };
    for (const m of EXP2_LINE_METHODS) row[m] = c?.methods[m]?.accuracy ?? 0;
    return row;
  });
  const exp2AllMethods: Array<[string, MethodMetrics]> = [
    'fixed_1',
    'fixed_3',
    'fixed_5',
    'adaptive',
    'variation_aware',
    'variation_aware_fixed_3',
  ].map((m) => [m, exp2Cond.methods[m]]);

  // ---------- Experiment 3 summary ----------
  const exp3KeyConditions: Exp3Condition[] = ['read_5', 'device_5', 'both_5', 'both_10']
    .map((id) => exp3.conditions.find((c) => c.condition_id === id))
    .filter((c): c is Exp3Condition => Boolean(c));
  const exp3StackData = exp3KeyConditions.map((c) => ({
    name: `${MODE_LABELS[c.mode]} ${smallLevel(c.level_pct)}`,
    image: c.percent_contribution.image,
    chip: c.percent_contribution.chip,
    interaction: c.percent_contribution.interaction,
    repeat: c.percent_contribution.repeat,
  }));
  const exp3Read5 = exp3.conditions.find((c) => c.condition_id === 'read_5');
  const exp3Device5 = exp3.conditions.find((c) => c.condition_id === 'device_5');

  // ---------- Experiment 4 ----------
  const exp4At = (mode: Mode, level: number): Exp4Condition | undefined =>
    exp4.conditions.find((c) => c.mode === mode && c.level_pct === level);
  const exp4Cond = exp4At(exp4Mode, exp4Level) ?? exp4.conditions[0];
  const exp4AccData = exp4Levels.map((l) => {
    const c = exp4At(exp4Mode, l);
    const row: Record<string, number | string> = { levelLabel: smallLevel(l) };
    for (const m of EXP4_LINE_METHODS) row[m] = c?.methods[m]?.accuracy ?? 0;
    return row;
  });
  const exp4ReadData = exp4Levels.map((l) => {
    const c = exp4At(exp4Mode, l);
    const row: Record<string, number | string> = { levelLabel: smallLevel(l) };
    for (const m of EXP4_LINE_METHODS) row[m] = c?.methods[m]?.mean_reads ?? 1;
    return row;
  });
  const exp4Read5 = exp4.conditions.find((c) => c.condition_id === 'read_5') ?? exp4.conditions[0];
  const exp4Read10 = exp4.conditions.find((c) => c.condition_id === 'read_10') ?? exp4.conditions[0];
  const exp4Device5 = exp4.conditions.find((c) => c.condition_id === 'device_5') ?? exp4.conditions[0];

  // ---------- Headline cards ----------
  const both5Exp2 = exp2.conditions.find((c) => c.condition_id === 'both_5') ?? exp2.conditions[0];
  const bestBoth5 = (Object.entries(both5Exp2.methods) as Array<[string, MethodMetrics]>).sort(
    (a, b) => b[1].accuracy - a[1].accuracy,
  )[0];
  const both5Fixed1 = both5Exp2.methods.fixed_1;
  const strategyName = (m: string) => METHOD_LABELS[m] ?? METHOD_SHORT[m] ?? m;

  // ---------- Exp3 key condition name for stacked label truncation ----------
  const exp3StackName = (c: Exp3Condition) => `${MODE_LABELS[c.mode]} ${smallLevel(c.level_pct)}`;

  return (
    <div className="space-y-6">
      <SectionTitle
        eyebrow="05 · Research results"
        title="연구 결과 — 숫자로 확인하는 판정 불안정성"
        description="실험 1~4와 최종 평가의 핵심 수치, 그래프, 조건별 비교입니다. 모든 값은 Python 연구 엔진이 생성한 결과이며 브라우저에서 다시 계산하지 않고 JSON을 그대로 표시합니다."
        right={
          <div className="flex flex-wrap gap-2">
            <Badge tone="teal">Python 결과 JSON</Badge>
            <Badge tone="slate">가상 모델 시뮬레이션</Badge>
          </div>
        }
      />

      {/* Headline */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <HeadlineCard
          label="최종 평가 정확도 · 0% 편차 (기준 멤리스터)"
          value={pct(tm.baseline_memristor_clean_accuracy, 2)}
          accent="bg-accent-teal"
          hint={
            <>
              일반 float {pct(tm.plain_float_accuracy, 2)} · 양자화 차이 {signedPp(tm.quantization_accuracy_gap_pp)}
              <br />
              공식 MNIST test 10,000장 · 편차 고려 모델 {pct(tm.variation_aware_memristor_clean_accuracy, 2)}
            </>
          }
        />
        <HeadlineCard
          label="실험 1 · 읽기 편차 5% 첫 읽기 → 5회 다수결"
          value={
            <span className="flex flex-wrap items-baseline gap-1.5">
              <span>{pct(read5.accuracy_first_read, 1)}</span>
              <span className="text-base font-medium text-slate-300">→</span>
              <span className="text-accent-teal">{pct(read5.accuracy_majority_10, 1)}</span>
            </span>
          }
          accent="bg-accent-blue"
          hint={
            <>
              평균 읽기 정확도 {pct(read5.accuracy_read_mean, 2)} · 반복 뒤집힘 {pct(read5.flip_rate, 1)}
              <br />
              같은 칩에서 다시 읽으면 줄어드는 변동이 있습니다.
            </>
          }
        />
        <HeadlineCard
          label="실험 1 · 소자 간 편차 5% (읽기 0%)"
          value={pct(device5.accuracy_read_mean, 2)}
          accent="bg-accent-amber"
          hint={
            <>
              반복 뒤집힘 <b className="text-teal-700">{pct(device5.flip_rate, 1)}</b> · 칩 불일치{' '}
              <b className="text-amber-800">{pct(device5.chip_disagreement_rate, 1)}</b>
              <br />
              반복은 안정적이지만 칩이 바뀌면 판정이 달라집니다.
            </>
          }
        />
        <HeadlineCard
          label={`실험 2 · 둘 다 5% 최고 정확도 (${strategyName(bestBoth5[0])})`}
          value={pct(bestBoth5[1].accuracy, 2)}
          accent="bg-accent-violet"
          hint={
            <>
              고정 1회 {pct(both5Fixed1?.accuracy, 2)} → {pct(bestBoth5[1].accuracy, 2)} · 평균 {bestBoth5[1].mean_reads.toFixed(1)}회 읽기
              <br />
              같은 조건에서 적응형은 {pct(both5Exp2.methods.adaptive?.accuracy, 2)} (평균 {both5Exp2.methods.adaptive?.mean_reads.toFixed(2)}회)
            </>
          }
        />
      </div>

      {/* ================= Experiment 1 ================= */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Experiment 1 · variation and reproducibility</p>
            <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
              <BarChart3 className="h-4 w-4 text-accent-teal" aria-hidden />
              편차가 판정을 어떻게 흔드는가
            </h3>
            <p className="mt-1 max-w-3xl text-xs leading-5 text-slate-500">
              검증 이미지 10,000장, 기준 멤리스터 모델. 주 칩에서 10회 반복(평균 읽기 정확도·뒤집힘)과 10개 칩 비교(칩 불일치)를 측정했습니다.
              읽기 편차와 소자 간 편차를 각각, 그리고 함께 키웠습니다.
            </p>
          </div>
          <Badge tone="slate">10,000장 · 주 칩 10회 · 비교 칩 10개</Badge>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 xl:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-slate-50/40 p-4">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">평균 읽기 정확도 vs 상대 편차</p>
                <p className="mt-0.5 text-[11px] text-slate-500">주 칩에서 반복 읽은 판정의 평균 정확도</p>
              </div>
              <LegendDots
                items={[
                  { label: MODE_LABELS.read, color: MODE_COLORS.read },
                  { label: MODE_LABELS.device, color: MODE_COLORS.device },
                  { label: MODE_LABELS.both, color: MODE_COLORS.both },
                ]}
              />
            </div>
            <div className="mt-3 h-[270px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={exp1AccuracyData} margin={{ top: 8, right: 12, left: -14, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2a2a2a" vertical={false} />
                  <XAxis dataKey="levelLabel" tick={{ fontSize: 10, fill: '#b3b3b3' }} axisLine={false} tickLine={false} />
                  <YAxis
                    domain={[0, 1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                    tick={{ fontSize: 10, fill: '#8f8f8f' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip content={<ChartTooltip formatter={(value: number) => pct(Number(value), 2)} />} />
                  {(['read', 'device', 'both'] as Mode[]).map((m) => (
                    <Line
                      key={m}
                      type="monotone"
                      dataKey={m}
                      name={MODE_LABELS[m]}
                      stroke={MODE_COLORS[m]}
                      strokeWidth={2.2}
                      dot={{ r: 2.5, strokeWidth: 0, fill: MODE_COLORS[m] }}
                      activeDot={{ r: 5 }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-slate-50/40 p-4">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">반복 뒤집힘 vs 상대 편차</p>
                <p className="mt-0.5 text-[11px] text-slate-500">10회 반복 중 판정이 모두 같지 않은 비율</p>
              </div>
              <LegendDots
                items={[
                  { label: MODE_LABELS.read, color: MODE_COLORS.read },
                  { label: MODE_LABELS.device, color: MODE_COLORS.device },
                  { label: MODE_LABELS.both, color: MODE_COLORS.both },
                ]}
              />
            </div>
            <div className="mt-3 h-[270px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={exp1FlipData} margin={{ top: 8, right: 12, left: -14, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2a2a2a" vertical={false} />
                  <XAxis dataKey="levelLabel" tick={{ fontSize: 10, fill: '#b3b3b3' }} axisLine={false} tickLine={false} />
                  <YAxis
                    domain={[0, 1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                    tick={{ fontSize: 10, fill: '#8f8f8f' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip content={<ChartTooltip formatter={(value: number) => pct(Number(value), 2)} />} />
                  {(['read', 'device', 'both'] as Mode[]).map((m) => (
                    <Line
                      key={m}
                      type="monotone"
                      dataKey={m}
                      name={MODE_LABELS[m]}
                      stroke={MODE_COLORS[m]}
                      strokeWidth={2.2}
                      strokeDasharray={m === 'device' ? '4 3' : undefined}
                      dot={{ r: 2.5, strokeWidth: 0, fill: MODE_COLORS[m] }}
                      activeDot={{ r: 5 }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-1 text-[10px] leading-4 text-slate-400">소자 간 편차만 있을 때는 반복 읽기 결과가 같아 뒤집힘이 0입니다(점선).</p>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-blue-100 bg-blue-50/60 p-3.5 text-xs leading-5 text-blue-950">
            <p className="font-bold">읽기 편차 5%</p>
            <p className="mt-1">
              평균 읽기 정확도 <b className="num">{pct(read5.accuracy_read_mean, 2)}</b> · 5회 다수결{' '}
              <b className="num">{pct(read5.accuracy_majority_10, 2)}</b>
            </p>
            <p className="text-blue-900/70">반복 뒤집힘 {pct(read5.flip_rate, 1)} · 예상 읽기 클리핑 {read5.read_expected_clipped_cells_per_read_primary.toFixed(1)}셀/읽기</p>
          </div>
          <div className="rounded-xl border border-amber-100 bg-amber-50/60 p-3.5 text-xs leading-5 text-amber-950">
            <p className="font-bold">소자 간 편차 5%</p>
            <p className="mt-1">
              평균 읽기 정확도 <b className="num">{pct(device5.accuracy_read_mean, 2)}</b> · 반복 뒤집힘{' '}
              <b className="num">{pct(device5.flip_rate, 1)}</b>
            </p>
            <p className="text-amber-900/70">칩 불일치 {pct(device5.chip_disagreement_rate, 1)} · 주 칩 생성 클리핑 {device5.device_clipped_cells_primary}셀</p>
          </div>
          <div className="rounded-xl border border-teal-100 bg-teal-50/60 p-3.5 text-xs leading-5 text-teal-950">
            <p className="font-bold">둘 다 5%</p>
            <p className="mt-1">
              평균 읽기 정확도 <b className="num">{pct(both5Exp1.accuracy_read_mean, 2)}</b> · 5회 다수결{' '}
              <b className="num">{pct(both5Exp1.accuracy_majority_10, 2)}</b>
            </p>
            <p className="text-teal-900/70">반복 뒤집힘 {pct(both5Exp1.flip_rate, 1)} · 칩 불일치 {pct(both5Exp1.chip_disagreement_rate, 1)}</p>
          </div>
        </div>

        <details className="mt-4 rounded-xl border border-slate-200 bg-[#1f1f1f]">
          <summary className="cursor-pointer px-4 py-3 text-xs font-semibold text-slate-600">
            실험 1 조건 18개 전체 표 보기 (정확도 · 뒤집힘 · 칩 불일치 · 클리핑)
          </summary>
          <div className="overflow-x-auto border-t border-slate-100">
            <table className="w-full min-w-[900px] text-left text-xs">
              <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-3.5 py-2.5 font-semibold">조건</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">읽기 / 소자 SD</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">평균 읽기 정확도</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">첫 읽기</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">5회 다수결</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">반복 뒤집힘</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">칩 불일치</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">평균 판정 여유</th>
                  <th className="px-3.5 py-2.5 text-right font-semibold">칩 / 읽기 클리핑(셀)</th>
                </tr>
              </thead>
              <tbody>
                {exp1.conditions.map((c) => (
                  <tr key={c.condition_id} className={cn('border-t border-slate-100', c.condition_id === 'both_5' && 'bg-teal-50/40')}>
                    <td className="px-3.5 py-2 font-semibold text-slate-700">
                      {MODE_LABELS[c.mode]} {smallLevel(c.level_pct)}
                      <span className="ml-1.5 font-mono text-[9px] font-normal text-slate-400">{c.condition_id}</span>
                    </td>
                    <td className="num px-3.5 py-2 text-right text-slate-500">
                      {c.read_sd_pct}% / {c.device_sd_pct}%
                    </td>
                    <td className="num px-3.5 py-2 text-right text-slate-700">{pct(c.accuracy_read_mean, 2)}</td>
                    <td className="num px-3.5 py-2 text-right text-slate-500">{pct(c.accuracy_first_read, 2)}</td>
                    <td className="num px-3.5 py-2 text-right text-slate-700">{pct(c.accuracy_majority_10, 2)}</td>
                    <td className="num px-3.5 py-2 text-right text-slate-700">{pct(c.flip_rate, 1)}</td>
                    <td className="num px-3.5 py-2 text-right text-slate-700">{pct(c.chip_disagreement_rate, 1)}</td>
                    <td className="num px-3.5 py-2 text-right text-slate-500">{c.mean_margin.toFixed(3)}</td>
                    <td className="num px-3.5 py-2 text-right text-slate-500">
                      {c.device_clipped_cells_primary} / {c.read_expected_clipped_cells_per_read_primary.toFixed(1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>

        <p className="mt-3 text-[11px] leading-5 text-slate-400">
          {exp1.caveat} 클리핑의 칩 값은 주 칩 생성 시 실제로 잘린 셀 수, 읽기 값은 읽기 1회당 기대 클리핑 셀 수입니다.
        </p>
      </Card>

      {/* ================= Experiment 2 ================= */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Experiment 2 · mitigation strategies</p>
            <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
              <FlaskConical className="h-4 w-4 text-accent-teal" aria-hidden />
              어떤 대응 전략이 효과가 있는가
            </h3>
            <p className="mt-1 max-w-3xl text-xs leading-5 text-slate-500">
              검증 이미지 10,000장을 5개 가상 칩에서 10회씩 판정 시뮬레이션(총 50,000회 결정)했습니다. 고정 1·3·5회 다수결, 검증 조정 적응형 다수결,
              편차 고려 학습, 편차 고려 + 3회 다수결을 비교합니다.
            </p>
          </div>
          <Badge tone="slate">5칩 × 10회 · 최대 5번 읽기</Badge>
        </div>

        <ModeLevelSelector
          mode={exp2Mode}
          level={exp2Level}
          levels={exp2Levels}
          onModeChange={setExp2Mode}
          onLevelChange={setExp2Level}
          className="mt-5"
        />

        <div className="mt-5 grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="rounded-2xl border border-slate-200 bg-slate-50/40 p-4 xl:col-span-7">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">정확도 vs 상대 편차 — {MODE_LABELS[exp2Mode]}</p>
                <p className="mt-0.5 text-[11px] text-slate-500">주요 4개 전략. 고정 3회·5회는 오른쪽 표에서 확인할 수 있습니다.</p>
              </div>
              <LegendDots
                items={EXP2_LINE_METHODS.map((m) => ({ label: METHOD_SHORT[m], color: METHOD_COLORS[m] }))}
              />
            </div>
            <div className="mt-3 h-[280px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={exp2LineData} margin={{ top: 8, right: 12, left: -14, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2a2a2a" vertical={false} />
                  <XAxis dataKey="levelLabel" tick={{ fontSize: 10, fill: '#b3b3b3' }} axisLine={false} tickLine={false} />
                  <YAxis
                    domain={[0, 1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                    tick={{ fontSize: 10, fill: '#8f8f8f' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip content={<ChartTooltip formatter={(value: number) => pct(Number(value), 2)} />} />
                  {EXP2_LINE_METHODS.map((m) => (
                    <Line
                      key={m}
                      type="monotone"
                      dataKey={m}
                      name={METHOD_LABELS[m] ?? m}
                      stroke={METHOD_COLORS[m]}
                      strokeWidth={2.2}
                      dot={{ r: 2.5, strokeWidth: 0, fill: METHOD_COLORS[m] }}
                      activeDot={{ r: 5 }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-[#1f1f1f] p-4 xl:col-span-5">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">
                  선택 조건: {MODE_LABELS[exp2Cond.mode]} {smallLevel(exp2Cond.level_pct)}
                </p>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  적응형 임계값 <span className="num">{exp2Cond.adaptive_threshold.toFixed(2)}</span> (검증 조정)
                </p>
              </div>
              <Badge tone="slate">{exp2Cond.condition_id}</Badge>
            </div>
            <div className="mt-3 overflow-x-auto rounded-xl border border-slate-200">
              <table className="w-full min-w-[440px] text-left text-xs">
                <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-400">
                  <tr>
                    <th className="px-3 py-2 font-semibold">전략</th>
                    <th className="px-3 py-2 font-semibold">정확도</th>
                    <th className="px-3 py-2 text-right font-semibold">뒤집힘</th>
                    <th className="px-3 py-2 text-right font-semibold">평균 읽기</th>
                    <th className="px-3 py-2 text-right font-semibold">정확도/읽기</th>
                  </tr>
                </thead>
                <tbody>
                  {exp2AllMethods.map(([m, metrics]) => (
                    <tr key={m} className={cn('border-t border-slate-100', m === 'variation_aware_fixed_3' && 'bg-amber-50/40')} title={exp2.methods[m]}>
                      <td className="px-3 py-2">
                        <span className="flex items-start gap-1.5">
                          <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: METHOD_COLORS[m] ?? '#7c7c7c' }} />
                          <span>
                            <span className="block font-semibold leading-4 text-slate-800">{METHOD_LABELS[m] ?? m}</span>
                            <span className="font-mono text-[9px] text-slate-400">{m}</span>
                          </span>
                        </span>
                      </td>
                      <td className="px-3 py-2">
                        <span className="num block font-semibold text-ink-900">{pct(metrics?.accuracy, 1)}</span>
                        <span className="mt-1 block h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                          <span
                            className="block h-full rounded-full"
                            style={{ width: `${Math.max(0, Math.min(1, metrics?.accuracy ?? 0)) * 100}%`, backgroundColor: METHOD_COLORS[m] ?? '#7c7c7c' }}
                          />
                        </span>
                      </td>
                      <td className="num px-3 py-2 text-right text-slate-600">{pct(metrics?.flip_rate, 1)}</td>
                      <td className="num px-3 py-2 text-right font-semibold text-slate-800">{metrics ? metrics.mean_reads.toFixed(2) : '—'}회</td>
                      <td className="num px-3 py-2 text-right text-slate-500">
                        {metrics && metrics.accuracy_per_read !== null && metrics.accuracy_per_read !== undefined ? metrics.accuracy_per_read.toFixed(2) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-2.5 text-[11px] leading-5 text-slate-500">
              {MODE_LABELS[exp2Cond.mode]} {smallLevel(exp2Cond.level_pct)}에서 고정 1회 {pct(exp2Cond.methods.fixed_1?.accuracy, 1)} → 적응형{' '}
              {pct(exp2Cond.methods.adaptive?.accuracy, 1)} (평균 {exp2Cond.methods.adaptive?.mean_reads.toFixed(2)}회), 편차 고려{' '}
              {pct(exp2Cond.methods.variation_aware?.accuracy, 1)} (평균 {exp2Cond.methods.variation_aware?.mean_reads.toFixed(1)}회), 편차 고려+3회{' '}
              {pct(exp2Cond.methods.variation_aware_fixed_3?.accuracy, 1)} (평균 {exp2Cond.methods.variation_aware_fixed_3?.mean_reads.toFixed(1)}회)입니다.
            </p>
          </div>
        </div>

        <InfoNote tone="amber" title="실험 2 해석 시 주의" className="mt-4">
          {exp2.caveat} 편차 고려 모델은 어떤 편차 조건에서도 같은 모델을 쓰므로, 학습 잡음(5%+5%)과 실제 조건이 다를 때 성능이 어떻게 변하는지도 함께 봐야 합니다.
          표의 정확도/읽기는 정확도를 평균 읽기 횟수로 나눈 비율형 지표이며 단독 품질 점수가 아닙니다.
        </InfoNote>
      </Card>

      {/* ================= Experiment 3 summary ================= */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Experiment 3 · variance components & agreement</p>
            <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
              <Layers className="h-4 w-4 text-accent-teal" aria-hidden />
              변동을 나누고 판정 일치도를 보다
            </h3>
            <p className="mt-1 max-w-3xl text-xs leading-5 text-slate-500">
              30장 × 10칩 × 5회 = 1,500회 판정 여유를 사진·칩·상호작용·반복 성분으로 분해하고 κ로 판정 일치를 요약했습니다. %GRR은 100·σ_gauge/σ_total,
              진단의 Gauge 분산 기여는 100·σ²_gauge/σ²_total입니다. 아래는 대표 조건 4개이며 조건 18개 전체, 난이도별 표, 블라인드 연습은 화면 4에서 볼 수 있습니다.
            </p>
          </div>
          <Badge tone="slate">1,500회 · ANOVA · κ</Badge>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="rounded-2xl border border-slate-200 bg-slate-50/40 p-4 xl:col-span-7">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">조건별 분산 기여 (%) — 100% 누적</p>
                <p className="mt-0.5 text-[11px] text-slate-500">판정 여유(1등−2등) 분산을 네 성분으로 분해</p>
              </div>
              <LegendDots
                items={[
                  { label: '사진 간', color: '#7c7c7c' },
                  { label: '칩 간', color: '#ffa42b' },
                  { label: '상호작용', color: '#539df5' },
                  { label: '반복', color: '#1ed760' },
                ]}
              />
            </div>
            <div className="mt-3 h-[290px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={exp3StackData} margin={{ top: 8, right: 8, left: -16, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2a2a2a" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#b3b3b3' }} axisLine={false} tickLine={false} />
                  <YAxis
                    domain={[0, 100]}
                    ticks={[0, 25, 50, 75, 100]}
                    tickFormatter={(v: number) => `${v}%`}
                    tick={{ fontSize: 10, fill: '#8f8f8f' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: 'rgba(255, 255, 255, 0.06)' }}
                    content={<ChartTooltip formatter={(value: number) => `${Number(value).toFixed(1)}%`} />}
                  />
                  <Bar dataKey="image" name="사진 간" stackId="v" fill="#7c7c7c" barSize={42} />
                  <Bar dataKey="chip" name="칩 간" stackId="v" fill="#ffa42b" barSize={42} />
                  <Bar dataKey="interaction" name="상호작용" stackId="v" fill="#539df5" barSize={42} />
                  <Bar dataKey="repeat" name="반복" stackId="v" fill="#1ed760" barSize={42} radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="min-w-0 xl:col-span-5">
            <div className="overflow-x-auto rounded-2xl border border-slate-200">
              <table className="w-full min-w-[430px] text-left text-xs">
                <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-400">
                  <tr>
                    <th className="px-3 py-2.5 font-semibold">조건</th>
                    <th className="px-3 py-2.5 font-semibold">진단</th>
                    <th className="px-3 py-2.5 text-right font-semibold">%GRR</th>
                    <th className="px-3 py-2.5 text-right font-semibold">반복 κ</th>
                    <th className="px-3 py-2.5 text-right font-semibold">정답 κ</th>
                  </tr>
                </thead>
                <tbody>
                  {exp3KeyConditions.map((c) => (
                    <tr key={c.condition_id} className="border-t border-slate-100">
                      <td className="px-3 py-2.5 font-semibold text-slate-700">
                        {exp3StackName(c)}
                        <span className="block font-mono text-[9px] font-normal text-slate-400">{c.condition_id}</span>
                      </td>
                      <td className="px-3 py-2.5">
                        <Badge tone={diagnosisTone(c.recommendation.diagnosis)}>{c.recommendation.diagnosis_ko}</Badge>
                      </td>
                      <td className="num px-3 py-2.5 text-right font-semibold text-ink-900">{c.percent_study_variation_gauge.toFixed(1)}%</td>
                      <td className="num px-3 py-2.5 text-right text-slate-600">{fmtKappa(c.kappa.within_chip.mean_fleiss_kappa)}</td>
                      <td className="num px-3 py-2.5 text-right text-slate-600">{fmtKappa(c.kappa.against_truth.mean_cohen_kappa)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="mt-3 space-y-2 text-xs leading-5 text-slate-600">
              {exp3Read5 && exp3Device5 && (
                <p className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5">
                  <span className="font-semibold text-slate-800">진단이 갈리는 지점:</span> 읽기 5%는 Gauge 변동 중 반복 성분이{' '}
                  <b className="num">{pct(exp3Read5.shares_of_gauge.repeat, 1)}</b>로 읽기 우세, 소자 간 5%는 칩 관련 성분이{' '}
                  <b className="num">{pct(exp3Device5.shares_of_gauge.chip_related, 1)}</b>로 칩 간 우세입니다. 둘 다 5%는 반복{' '}
                  {pct(exp3.conditions.find((c) => c.condition_id === 'both_5')?.shares_of_gauge.repeat ?? 0, 1)} · 칩 관련{' '}
                  {pct(exp3.conditions.find((c) => c.condition_id === 'both_5')?.shares_of_gauge.chip_related ?? 0, 1)}입니다.
                </p>
              )}
              <p className="rounded-xl border border-slate-200 bg-[#1f1f1f] p-3.5 text-[11px] text-slate-500">
                κ 요약: 같은 칩 반복 간 일치(within-chip Fleiss), 칩 간 일치(between-chip Fleiss), 정답 대비 일치(against-truth Cohen)를 조건별로 계산합니다.
                블라인드 5세트 자동 분류기는 조건 종류·상대 크기에서 {pct(blind.accuracy_mode, 0)} 일치했지만, 같은 참조 격자를 사용한 최소 점검이며 사람
                블라인드 테스트는 수행되지 않았습니다.
              </p>
            </div>
          </div>
        </div>
        <p className="mt-3 text-[11px] leading-5 text-slate-400">{exp3.caveat}</p>
      </Card>

      {/* ================= Experiment 4 ================= */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Experiment 4 · 3σ re-judgment rule</p>
            <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
              <Clock className="h-4 w-4 text-accent-teal" aria-hidden />
              3σ 재판정 규칙 — 애매하면 다시 읽기
            </h3>
            <p className="mt-1 max-w-3xl text-xs leading-5 text-slate-500">
              실험 3에서 같은 조건의 반복성 σ_repeat을 가져와 임계값 3σ를 정합니다. 첫 읽기의 판정 여유가 3σ보다 크면 바로 종료하고, 작으면 최대 5회까지
              한 번씩 더 읽어 다수결합니다. 공식 평가 데이터 10,000장, 칩 5개 × 10회 시뮬레이션입니다.
            </p>
          </div>
          <Badge tone="slate">test 10,000장 · 최대 5회</Badge>
        </div>

        <ModeLevelSelector
          mode={exp4Mode}
          level={exp4Level}
          levels={exp4Levels}
          onModeChange={setExp4Mode}
          onLevelChange={setExp4Level}
          className="mt-5"
        />

        <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <div className="rounded-2xl border border-rose-100 bg-rose-50/50 p-4">
            <p className="text-[11px] font-semibold text-rose-900/70">3σ 재판정 임계값 ({exp4Cond.sigma_multiplier}×σ_repeat)</p>
            <p className="num mt-1.5 text-2xl font-semibold text-rose-900">{exp4Cond.three_sigma_threshold.toFixed(3)}</p>
            <p className="mt-1 text-[11px] text-rose-900/60">이 값보다 판정 여유가 작으면 추가로 읽습니다.</p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4">
            <p className="text-[11px] font-semibold text-slate-500">검증 조정 적응형 임계값</p>
            <p className="num mt-1.5 text-2xl font-semibold text-ink-900">{exp4Cond.validation_tuned_threshold.toFixed(3)}</p>
            <p className="mt-1 text-[11px] text-slate-500">검증 데이터에서 고른 비교 기준입니다.</p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4">
            <p className="text-[11px] font-semibold text-slate-500">실험 3에서 가져온 σ_repeat</p>
            <p className="num mt-1.5 text-2xl font-semibold text-teal-700">{exp4Cond.sigma_repeat_from_exp3.toFixed(3)}</p>
            <p className="mt-1 text-[11px] text-slate-500">같은 편차 조건의 반복성 표준편차입니다.</p>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4">
            <p className="text-[11px] font-semibold text-slate-500">재판정 상한 · 결정 횟수</p>
            <p className="num mt-1.5 text-2xl font-semibold text-ink-900">최대 {exp4.max_reads}회</p>
            <p className="mt-1 text-[11px] text-slate-500">칩 {exp4.decision_trials}개 × 10회 반복 결정</p>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 xl:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-slate-50/40 p-4">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">정확도 vs 상대 편차 — {MODE_LABELS[exp4Mode]}</p>
                <p className="mt-0.5 text-[11px] text-slate-500">{exp4.max_reads - 1}회 추가 읽기 상한, 세 전략 비교</p>
              </div>
              <LegendDots items={EXP4_LINE_METHODS.map((m) => ({ label: METHOD_SHORT[m], color: METHOD_COLORS[m] }))} />
            </div>
            <div className="mt-3 h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={exp4AccData} margin={{ top: 8, right: 12, left: -14, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2a2a2a" vertical={false} />
                  <XAxis dataKey="levelLabel" tick={{ fontSize: 10, fill: '#b3b3b3' }} axisLine={false} tickLine={false} />
                  <YAxis
                    domain={[0, 1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                    tick={{ fontSize: 10, fill: '#8f8f8f' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip content={<ChartTooltip formatter={(value: number) => pct(Number(value), 2)} />} />
                  {EXP4_LINE_METHODS.map((m) => (
                    <Line
                      key={m}
                      type="monotone"
                      dataKey={m}
                      name={METHOD_LABELS[m] ?? m}
                      stroke={METHOD_COLORS[m]}
                      strokeWidth={2.2}
                      dot={{ r: 2.5, strokeWidth: 0, fill: METHOD_COLORS[m] }}
                      activeDot={{ r: 5 }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-slate-50/40 p-4">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">평균 읽기 횟수 vs 상대 편차 — {MODE_LABELS[exp4Mode]}</p>
                <p className="mt-0.5 text-[11px] text-slate-500">첫 읽기 + 추가 재판정 평균 횟수</p>
              </div>
              <LegendDots items={EXP4_LINE_METHODS.map((m) => ({ label: METHOD_SHORT[m], color: METHOD_COLORS[m] }))} />
            </div>
            <div className="mt-3 h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={exp4ReadData} margin={{ top: 8, right: 12, left: -18, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#2a2a2a" vertical={false} />
                  <XAxis dataKey="levelLabel" tick={{ fontSize: 10, fill: '#b3b3b3' }} axisLine={false} tickLine={false} />
                  <YAxis
                    domain={[1, 5]}
                    ticks={[1, 2, 3, 4, 5]}
                    tickFormatter={(v: number) => `${v}회`}
                    tick={{ fontSize: 10, fill: '#8f8f8f' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip content={<ChartTooltip formatter={(value: number) => `${Number(value).toFixed(2)}회`} />} />
                  {EXP4_LINE_METHODS.map((m) => (
                    <Line
                      key={m}
                      type="monotone"
                      dataKey={m}
                      name={METHOD_LABELS[m] ?? m}
                      stroke={METHOD_COLORS[m]}
                      strokeWidth={2.2}
                      dot={{ r: 2.5, strokeWidth: 0, fill: METHOD_COLORS[m] }}
                      activeDot={{ r: 5 }}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-1 text-[10px] leading-4 text-slate-400">고정 3회·5회는 각각 3회·5회에 수평으로 겹칩니다. 소자 간 편차만 있으면 σ_repeat=0이라 세 전략 모두 1회에서 끝납니다.</p>
          </div>
        </div>

        <div className="mt-5 overflow-x-auto rounded-xl border border-slate-200">
          <table className="w-full min-w-[820px] text-left text-xs">
            <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-3.5 py-2.5 font-semibold">전략 ({MODE_LABELS[exp4Cond.mode]} {smallLevel(exp4Cond.level_pct)})</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">정확도</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">반복 뒤집힘</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">평균 읽기</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">평균 추가 읽기</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">최대 5회 도달 비율</th>
                <th className="px-3.5 py-2.5 text-right font-semibold">정확도/읽기</th>
              </tr>
            </thead>
            <tbody>
              {['fixed_1', 'fixed_3', 'fixed_5', 'adaptive_tuned', 'three_sigma'].map((m) => {
                const row = exp4Cond.methods[m];
                const highlight = m === 'three_sigma';
                return (
                  <tr key={m} className={cn('border-t border-slate-100', highlight && 'bg-rose-50/50')}>
                    <td className="px-3.5 py-2.5">
                      <span className="flex items-center gap-2">
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: METHOD_COLORS[m] ?? '#7c7c7c' }} />
                        <span className={cn('font-semibold', highlight ? 'text-rose-900' : 'text-slate-800')}>{METHOD_LABELS[m] ?? m}</span>
                        <span className="font-mono text-[9px] text-slate-400">{m}</span>
                      </span>
                    </td>
                    <td className="num px-3.5 py-2.5 text-right font-semibold text-ink-900">{pct(row?.accuracy, 2)}</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{pct(row?.flip_rate, 1)}</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{row ? row.mean_reads.toFixed(2) : '—'}회</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{row ? row.mean_extra_reads.toFixed(2) : '—'}회</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-600">{pct(row?.overread_rate, 1)}</td>
                    <td className="num px-3.5 py-2.5 text-right text-slate-500">
                      {row && row.accuracy_per_read !== null && row.accuracy_per_read !== undefined ? row.accuracy_per_read.toFixed(2) : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 lg:grid-cols-3">
          <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-3.5 text-xs leading-5 text-slate-600">
            <p className="font-bold text-slate-800">읽기 5% — 적은 추가 읽기</p>
            <p className="mt-1">
              3σ <b className="num text-rose-900">{pct(exp4Read5.methods.three_sigma?.accuracy, 2)}</b> · 평균{' '}
              {exp4Read5.methods.three_sigma?.mean_reads.toFixed(2)}회 vs 조정 적응형 {pct(exp4Read5.methods.adaptive_tuned?.accuracy, 2)} ·{' '}
              {exp4Read5.methods.adaptive_tuned?.mean_reads.toFixed(2)}회
            </p>
            <p className="mt-1 text-[11px] text-slate-500">고정 1회 {pct(exp4Read5.methods.fixed_1?.accuracy, 2)} → 3σ {pct(exp4Read5.methods.three_sigma?.accuracy, 2)}</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-3.5 text-xs leading-5 text-slate-600">
            <p className="font-bold text-slate-800">읽기 10% — 정확도와 비용의 교환</p>
            <p className="mt-1">
              3σ <b className="num text-rose-900">{pct(exp4Read10.methods.three_sigma?.accuracy, 2)}</b> · 평균{' '}
              {exp4Read10.methods.three_sigma?.mean_reads.toFixed(2)}회 vs 조정 적응형 {pct(exp4Read10.methods.adaptive_tuned?.accuracy, 2)} ·{' '}
              {exp4Read10.methods.adaptive_tuned?.mean_reads.toFixed(2)}회
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              고정 1회 {pct(exp4Read10.methods.fixed_1?.accuracy, 2)} → 3σ {pct(exp4Read10.methods.three_sigma?.accuracy, 2)}. 3σ가 더 적게 읽지만 정확도는 조정 적응형보다 낮습니다.
            </p>
          </div>
          <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-3.5 text-xs leading-5 text-amber-950">
            <p className="font-bold">소자 간 5% — 재판정이 듣지 않는 조건</p>
            <p className="mt-1">
              σ_repeat {exp4Device5.sigma_repeat_from_exp3.toFixed(3)} → 3σ 임계값 {exp4Device5.three_sigma_threshold.toFixed(3)}
            </p>
            <p className="mt-1 text-[11px] text-amber-900/70">
              판정 여유가 0보다 크면 첫 읽기에서 종료해 평균 {exp4Device5.methods.three_sigma?.mean_reads.toFixed(1)}회, 정확도{' '}
              {pct(exp4Device5.methods.three_sigma?.accuracy, 2)}로 고정 1회와 같습니다. 고정된 칩 오차는 다시 읽어도 줄지 않습니다.
            </p>
          </div>
        </div>

        <details className="mt-4 rounded-xl border border-slate-200 bg-[#1f1f1f]">
          <summary className="cursor-pointer px-4 py-3 text-xs font-semibold text-slate-600">
            3σ 재판정 규칙의 한계 {exp4.limitations.length}가지 보기
          </summary>
          <ul className="grid grid-cols-1 gap-x-6 gap-y-1.5 border-t border-slate-100 px-4 py-3 text-[11px] leading-5 text-slate-500 lg:grid-cols-2">
            {exp4.limitations.map((item) => (
              <li key={item} className="flex gap-2">
                <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-slate-400" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </details>
        <p className="mt-3 text-[11px] leading-5 text-slate-400">{exp4.caveat}</p>
      </Card>

      {/* ================= Final evaluation + data policy + exp5 ================= */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <Card className="p-5 sm:p-6 xl:col-span-7">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <p className="eyebrow mb-1">Final evaluation · untouched test split</p>
              <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
                <ShieldCheck className="h-4 w-4 text-accent-teal" aria-hidden />
                최종 평가 — 0% 편차에서 모델 자체의 성능
              </h3>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                공식 MNIST test 10,000장을 편차 0% 조건에서 평가했습니다. 이 데이터는 학습, 조기 종료, 임계값 조정, 난이도 선정에 사용하지 않았습니다.
              </p>
            </div>
            <Badge tone="teal"><CheckCircle2 className="h-3 w-3" /> 미사용 test 분리</Badge>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4">
              <p className="text-[11px] font-semibold text-slate-500">일반 float 모델</p>
              <p className="num mt-1.5 text-[28px] font-semibold leading-none text-ink-900">{pct(tm.plain_float_accuracy, 2)}</p>
              <p className="mt-1.5 text-[11px] text-slate-500">연속 가중치 기준</p>
            </div>
            <div className="rounded-2xl border border-teal-200 bg-teal-50/60 p-4">
              <p className="text-[11px] font-semibold text-teal-800">기준 멤리스터 (64단계, 0% 편차)</p>
              <p className="num mt-1.5 text-[28px] font-semibold leading-none text-accent-teal">{pct(tm.baseline_memristor_clean_accuracy, 2)}</p>
              <p className="mt-1.5 text-[11px] text-teal-900/70">양자화 차이 {signedPp(tm.quantization_accuracy_gap_pp)}</p>
            </div>
            <div className="rounded-2xl border border-amber-200 bg-amber-50/60 p-4">
              <p className="text-[11px] font-semibold text-amber-900">편차 고려 학습 멤리스터 (0% 편차)</p>
              <p className="num mt-1.5 text-[28px] font-semibold leading-none text-amber-900">{pct(tm.variation_aware_memristor_clean_accuracy, 2)}</p>
              <p className="mt-1.5 text-[11px] text-amber-900/70">기준 대비 {signedPp(tm.variation_aware_vs_baseline_clean_gap_pp)}</p>
            </div>
          </div>

          <div className="mt-4 grid gap-2 rounded-2xl border border-slate-200 bg-[#1f1f1f] p-4 text-xs leading-5 text-slate-600">
            <p>
              <span className="font-semibold text-slate-800">데이터 분리:</span> 학습 {manifest.data.sizes.train.toLocaleString()}장 · 검증{' '}
              {manifest.data.sizes.validation.toLocaleString()}장 · 최종 평가 {manifest.data.sizes.test.toLocaleString()}장 (분리 시드{' '}
              <span className="font-mono">{manifest.data.split_seed}</span>, 학습·검증 겹침 {manifest.data.train_validation_index_overlap}장)
            </p>
            <p>
              <span className="font-semibold text-slate-800">정책:</span> {manifest.data.policy}
            </p>
            <p>
              <span className="font-semibold text-slate-800">학습 요약:</span> 일반 모델 최적 epoch {manifest.training.plain.best_epoch} (검증 clean 정확도{' '}
              {pct(manifest.training.plain.best_clean_memristor_val_accuracy, 2)}), 편차 고려 모델 최적 epoch{' '}
              {manifest.training.variation_aware.best_epoch} (검증 clean 정확도 {pct(manifest.training.variation_aware.best_clean_memristor_val_accuracy, 2)}).{' '}
              {tm.note}
            </p>
          </div>
        </Card>

        <Card className="p-5 sm:p-6 xl:col-span-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="eyebrow mb-1">Experiment 5 · deferred</p>
              <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
                <AlertTriangle className="h-4 w-4 text-accent-amber" aria-hidden />
                실험 5 — 소자 비선형성은 보류
              </h3>
            </div>
            <Badge tone="amber">보류</Badge>
          </div>

          <div className="mt-4 rounded-2xl border border-amber-200 bg-amber-50/70 p-4">
            <p className="text-sm font-bold text-amber-950">검증된 소자 물리 모델이 아직 없습니다</p>
            <p className="mt-2 text-xs leading-6 text-amber-950/80">{exp5.note}</p>
            <p className="mt-2 text-xs leading-6 text-amber-950/80">
              실험 5의 임시 수치(비선형성 {exp5.provisional_nonlinearity_values.join(' / ')})는 검증되지 않은 값이므로 계산에 사용하지 않았습니다.
            </p>
            <p className="mt-2 font-mono text-[10px] text-amber-900/60">status: {exp5.status}</p>
          </div>

          <div className="mt-4 space-y-2 text-[11px] leading-5 text-slate-500">
            <p>
              <span className="font-semibold text-slate-700">난이도 그룹:</span> 검증 이미지 30장을 기준 모델의 clean 판정 여유 순으로 쉬움·보통·어려움
              10장씩 나눴습니다. 난이도 선정에도 공식 test는 쓰지 않았습니다.
            </p>
            <p>
              <span className="font-semibold text-slate-700">보고서:</span> 전체 표·그림·한계는 저장소의{' '}
              <span className="font-mono text-[10px]">results/SUMMARY_REPORT.md</span>와 <span className="font-mono text-[10px]">results/figures/</span>에 있습니다.
            </p>
          </div>
        </Card>
      </div>

      <InfoNote tone="slate" title="수치 일관성과 범위">
        이 화면의 실험 1~4 수치는 Python이 생성한 <span className="font-mono">experiments.json</span>, 최종 평가 수치는{' '}
        <span className="font-mono">manifest.json</span>에서 직접 읽습니다. 브라우저에서 별도로 다시 계산하지 않으므로 보고서·JSON·대시보드가 같은 값을
        표시합니다. 모든 결과는 가상 멤리스터 모델 시뮬레이션이며 실제 칩 측정이 아닙니다.
      </InfoNote>
    </div>
  );
}
