import { useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, Cpu, Grid3X3, Layers, MousePointerClick } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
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
  ModeLevelSelector,
  PixelImage,
  SectionTitle,
} from '../components/ui';
import {
  cn,
  DIFFICULTY_LABELS,
  MODE_LABELS,
  normalizeLevels,
  pct,
  smallLevel,
} from '../lib/format';
import type {
  ChipLabFile,
  ChipLabScenario,
  Difficulty,
  GaugeImagesFile,
  Mode,
} from '../lib/types';

interface ChipCompareScreenProps {
  chipLab: ChipLabFile;
  gaugeImages: GaugeImagesFile;
}

interface ChipView {
  chipId: number;
  label: string;
  shortName: string;
  reads: Array<{ repeat: number; pred: number; margin: number; top1Prob: number }>;
  majority: number;
  stable: boolean;
  meanMargin: number;
  minMargin: number;
  maxMargin: number;
  stats: ChipLabScenario['chips'][number];
}

function explainDifference(mode: Mode, levelPct: number): string {
  if (levelPct === 0) {
    return '두 편차가 모두 0%입니다. 6개 칩은 같은 전도도로 프로그래밍되고 읽기 잡음도 없으므로, 판정과 판정 여유가 모두 같아야 합니다.';
  }
  if (mode === 'read') {
    return '이 조건은 소자 간 편차가 0%입니다. 6개 칩의 전도도는 모두 같습니다. 그러나 칩을 읽을 때마다 새 읽기 잡음이 생기므로, 서로 다른 칩을 한 번씩 읽은 결과와 같은 칩의 5회 반복 결과가 달라질 수 있습니다.';
  }
  if (mode === 'device') {
    return '이 조건은 읽기 편차가 0%입니다. 한 칩을 5회 반복하면 같은 판정이 나옵니다. 그러나 칩을 만들 때 셀마다 고정된 전도도 오프셋이 다르게 생기므로, 칩마다 판정과 판정 여유가 달라집니다.';
  }
  return '칩마다 생성 시 고정된 전도도 오프셋이 다르고, 같은 칩에서도 읽을 때마다 새 읽기 잡음이 더해집니다. 그래서 칩 간 차이와 칩 내부 반복 흔들림이 동시에 나타납니다.';
}

export function ChipCompareScreen({ chipLab, gaugeImages }: ChipCompareScreenProps) {
  const levels = useMemo(() => normalizeLevels(chipLab.scenarios.map((s) => s.level_pct)), [chipLab.scenarios]);
  const [mode, setMode] = useState<Mode>('both');
  const [level, setLevel] = useState(5);
  const defaultImageId = useMemo(() => {
    const hard = gaugeImages.images.find((img) => img.difficulty === 'hard');
    return hard ? hard.image_id : 0;
  }, [gaugeImages.images]);
  const [imageId, setImageId] = useState<number>(defaultImageId);
  const [selectedChipId, setSelectedChipId] = useState(0);

  const scenario = useMemo(
    () => chipLab.scenarios.find((s) => s.mode === mode && s.level_pct === level) ?? chipLab.scenarios[0],
    [chipLab.scenarios, mode, level],
  );
  const image = gaugeImages.images.find((img) => img.image_id === imageId) ?? gaugeImages.images[0];
  const nChips = chipLab.n_chips;
  const nImages = chipLab.n_images;
  const repeats = chipLab.repeats;

  const { chipViews, distinctMajorities, unanimous } = useMemo(() => {
    const views: ChipView[] = [];
    for (let c = 0; c < nChips; c++) {
      const reads = Array.from({ length: repeats }, (_, r) => {
        const idx = (c * nImages + image.image_id) * repeats + r;
        return {
          repeat: r + 1,
          pred: scenario.pred[idx],
          margin: scenario.margin[idx],
          top1Prob: scenario.top1_prob[idx],
        };
      });
      const stats = scenario.chips.find((s) => s.chip_id === c) ?? scenario.chips[c];
      const majority = scenario.chip_majority[c * nImages + image.image_id];
      const margins = reads.map((r) => r.margin);
      views.push({
        chipId: c,
        label: stats.label,
        shortName: stats.label.replace('Chip ', ''),
        reads,
        majority,
        stable: reads.every((r) => r.pred === reads[0].pred),
        meanMargin: margins.reduce((a, b) => a + b, 0) / margins.length,
        minMargin: Math.min(...margins),
        maxMargin: Math.max(...margins),
        stats,
      });
    }
    const distinct = Array.from(new Set(views.map((v) => v.majority))).sort((a, b) => a - b);
    return { chipViews: views, distinctMajorities: distinct, unanimous: distinct.length === 1 };
  }, [scenario, nChips, nImages, repeats, image.image_id]);

  const selectedChip = chipViews[selectedChipId] ?? chipViews[0];
  const chartData = chipViews.map((v) => ({
    chip: v.shortName,
    label: v.label,
    meanMargin: Number(v.meanMargin.toFixed(5)),
    selected: v.chipId === selectedChip.chipId,
  }));
  const selectedWrongCount = chipViews.filter((v) => v.majority !== image.true_label).length;

  // Group thumbnails by difficulty for easy browsing.
  const difficultyOrder: Difficulty[] = ['easy', 'normal', 'hard'];

  return (
    <div className="space-y-6">
      <SectionTitle
        eyebrow="03 · Chip-to-chip comparison"
        title="같은 사진을 6개 가상 칩에 넣으면 어떻게 될까"
        description="Python 연구 엔진이 검증 이미지 30장을 6개 가상 칩에 넣고 칩마다 5회 읽은 결과입니다. 편차 종류와 크기를 바꾸고, 이미지와 칩을 선택해 판정이 갈리는 이유를 확인하세요."
        right={
          <div className="flex flex-wrap gap-2">
            <Badge tone="slate">30장 × 6칩 × 5회</Badge>
            <Badge tone="teal">Python 생성 결과</Badge>
          </div>
        }
      />

      <ModeLevelSelector
        mode={mode}
        level={level}
        levels={levels}
        onModeChange={setMode}
        onLevelChange={setLevel}
      />

      {/* Summary row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="p-4 sm:p-5">
          <p className="eyebrow mb-2">테스트 이미지</p>
          <div className="flex items-center gap-3.5">
            <PixelImage pixels={image.pixels} size={68} label={`검증 이미지 ${image.image_id}`} />
            <div>
              <div className="flex items-baseline gap-2">
                <span className="num text-4xl font-semibold leading-none text-ink-900">{image.true_label}</span>
                <span className="text-xs text-slate-400">실제 정답</span>
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <Badge tone={image.difficulty === 'hard' ? 'red' : image.difficulty === 'normal' ? 'amber' : 'green'}>
                  {DIFFICULTY_LABELS[image.difficulty]}
                </Badge>
                <span className="num text-[11px] text-slate-400">검증 #{image.image_id} · clean m {image.clean_margin.toFixed(3)}</span>
              </div>
            </div>
          </div>
        </Card>

        <Card className="p-4 sm:p-5">
          <p className="eyebrow mb-2">6개 칩의 다수결 판정</p>
          {unanimous ? (
            <>
              <div className="flex items-baseline gap-2">
                <span className="num text-4xl font-semibold leading-none text-accent-teal">{distinctMajorities[0]}</span>
                <span className="text-xs font-semibold text-teal-700">만장일치</span>
              </div>
              <p className="mt-2 text-xs text-slate-500">
                {distinctMajorities[0] === image.true_label ? '6개 칩 모두 정답을 냈습니다.' : '6개 칩 모두 같은 오답을 냈습니다.'}
              </p>
            </>
          ) : (
            <>
              <div className="flex flex-wrap items-baseline gap-2">
                {distinctMajorities.map((d) => (
                  <span key={d} className={cn('num text-4xl font-semibold leading-none', d === image.true_label ? 'text-accent-teal' : 'text-accent-red')}>
                    {d}
                  </span>
                ))}
              </div>
              <p className="mt-2 text-xs leading-5 text-slate-500">
                칩마다 다수결 판정이 <b className="text-ink-900">{distinctMajorities.length}가지</b>로 갈렸습니다. 정답을 낸 칩 {nChips - selectedWrongCount}개 · 오답 {selectedWrongCount}개.
              </p>
            </>
          )}
        </Card>

        <Card className="p-4 sm:p-5">
          <p className="eyebrow mb-2">이 조건의 칩 일치율 (30장)</p>
          <div className="flex items-baseline gap-2">
            <span className="num text-4xl font-semibold leading-none text-ink-900">{pct(scenario.chip_unanimity_rate, 1)}</span>
            <span className="text-xs text-slate-400">만장일치 이미지</span>
          </div>
          <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-100">
            <div className="h-full rounded-full bg-accent-teal" style={{ width: `${scenario.chip_unanimity_rate * 100}%` }} />
          </div>
          <p className="mt-2 text-xs text-slate-500">
            칩 간 불일치 <b className="num text-slate-700">{pct(scenario.chip_disagreement_rate, 1)}</b> · 6개 칩 다수결 기준
          </p>
        </Card>

        <Card className="p-4 sm:p-5">
          <p className="eyebrow mb-2">현재 편차 조건</p>
          <p className="text-lg font-bold text-ink-900">{MODE_LABELS[mode]} · {smallLevel(level)}</p>
          <div className="mt-3 space-y-1.5 text-xs text-slate-500">
            <div className="flex justify-between gap-2">
              <span>읽기 편차 σ_read</span>
              <span className="num font-semibold text-slate-800">{scenario.read_sd_pct}%</span>
            </div>
            <div className="flex justify-between gap-2">
              <span>소자 간 편차 σ_device</span>
              <span className="num font-semibold text-slate-800">{scenario.device_sd_pct}%</span>
            </div>
            <div className="flex justify-between gap-2 border-t border-slate-100 pt-1.5">
              <span>이 사진에서 오답 칩</span>
              <span className="num font-semibold text-slate-800">{selectedWrongCount} / {nChips}</span>
            </div>
          </div>
        </Card>
      </div>

      {/* Image chooser */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Image set</p>
            <h3 className="text-[18px] font-semibold leading-[1.3] text-ink-900">검증 이미지 30장 중 하나 선택</h3>
          </div>
          <p className="text-xs text-slate-500">
            난이도는 기준 모델의 clean 판정 여유로 나눈 검증 데이터 그룹입니다. 최종 평가 데이터는 사용하지 않았습니다.
          </p>
        </div>
        <div className="mt-4 space-y-3">
          {difficultyOrder.map((difficulty) => (
            <div key={difficulty} className="flex flex-col gap-2 sm:flex-row sm:items-center">
              <div className="flex w-24 shrink-0 items-center gap-2">
                <span
                  className={cn(
                    'h-2 w-2 rounded-full',
                    difficulty === 'easy' ? 'bg-emerald-500' : difficulty === 'normal' ? 'bg-amber-500' : 'bg-rose-500',
                  )}
                />
                <span className="text-xs font-semibold text-slate-600">{DIFFICULTY_LABELS[difficulty]}</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {gaugeImages.images
                  .filter((img) => img.difficulty === difficulty)
                  .map((img) => (
                    <button
                      key={img.image_id}
                      type="button"
                      onClick={() => setImageId(img.image_id)}
                      title={`이미지 #${img.image_id} · 정답 ${img.true_label} · clean margin ${img.clean_margin.toFixed(3)}`}
                      aria-label={`이미지 ${img.image_id}, 정답 ${img.true_label}, ${DIFFICULTY_LABELS[difficulty]}`}
                      aria-pressed={img.image_id === image.image_id}
                      className={cn(
                        'relative rounded-lg p-0.5 transition',
                        img.image_id === image.image_id
                          ? 'bg-[#1f1f1f] ring-2 ring-accent-teal ring-offset-2 ring-offset-[#121212]'
                          : 'bg-[#1f1f1f] hover:bg-[#2a2a2a]',
                      )}
                    >
                      <PixelImage pixels={img.pixels} size={38} className="rounded-md border-0" label="" />
                    </button>
                  ))}
              </div>
            </div>
          ))}
        </div>
      </Card>

      {/* Chip cards */}
      <div>
        <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
          <div>
            <p className="eyebrow mb-1">Virtual chips</p>
            <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
              <Layers className="h-4 w-4 text-accent-teal" aria-hidden />
              칩 카드 — 클릭하면 자세히 볼 수 있습니다
            </h3>
          </div>
          <p className="flex items-center gap-1.5 text-xs text-slate-500">
            <MousePointerClick className="h-3.5 w-3.5" aria-hidden />
            선택한 칩: <b className="text-ink-900">{selectedChip.label}</b>
          </p>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {chipViews.map((chip) => {
            const correct = chip.majority === image.true_label;
            const selected = chip.chipId === selectedChip.chipId;
            const flips = chip.reads.filter((r) => r.pred !== chip.reads[0].pred).length;
            return (
              <button
                key={chip.chipId}
                type="button"
                onClick={() => setSelectedChipId(chip.chipId)}
                aria-pressed={selected}
                className={cn(
                  'card group p-4 text-left transition sm:p-5',
                  selected ? 'bg-[#1f1f1f] ring-2 ring-accent-teal ring-offset-2 ring-offset-[#121212]' : 'hover:-translate-y-0.5 hover:bg-[#1f1f1f] hover:shadow-lift',
                )}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#2a2a2a] font-mono text-xs font-bold text-white">
                      {chip.shortName}
                    </span>
                    <div>
                      <p className="text-sm font-bold text-ink-900">{chip.label}</p>
                      <p className="text-[10px] text-slate-400">
                        {chip.stats.device_std_pct > 0 ? `고정 오프셋 SD ${chip.stats.realized_offset_sd_pct.toFixed(2)}%` : '고정 전도도 오프셋 없음'}
                      </p>
                    </div>
                  </div>
                  <Badge tone={correct ? 'green' : 'red'}>
                    {correct ? <CheckCircle2 className="h-3 w-3" aria-hidden /> : <AlertTriangle className="h-3 w-3" aria-hidden />}
                    {correct ? '정답' : '오답'}
                  </Badge>
                </div>

                <div className="mt-4 flex items-end justify-between gap-3">
                  <div className="flex items-baseline gap-2">
                    <span className={cn('num text-[44px] font-semibold leading-none', correct ? 'text-ink-900' : 'text-accent-red')}>
                      {chip.majority}
                    </span>
                    <span className="text-[11px] text-slate-400">5회 다수결</span>
                  </div>
                  <div className="text-right">
                    <p className="text-[10px] text-slate-400">평균 판정 여유</p>
                    <p className="num text-base font-semibold text-slate-800">{chip.meanMargin.toFixed(3)}</p>
                  </div>
                </div>

                <div className="mt-3.5">
                  <div className="mb-1.5 flex items-center justify-between text-[10px] text-slate-400">
                    <span>5회 읽기 결과</span>
                    <span className={cn('font-semibold', chip.stable ? 'text-teal-700' : 'text-amber-700')}>
                      {chip.stable ? '반복 안정' : `반복 중 ${flips}회 변화`}
                    </span>
                  </div>
                  <div className="grid grid-cols-5 gap-1.5">
                    {chip.reads.map((r) => {
                      const differs = r.pred !== chip.reads[0].pred;
                      return (
                        <div
                          key={r.repeat}
                          className={cn(
                            'rounded-lg border px-1 py-1.5 text-center',
                            differs ? 'border-amber-300 bg-amber-50' : 'border-slate-200 bg-slate-50',
                          )}
                          title={`읽기 ${r.repeat}: 예측 ${r.pred}, 윗확률 ${(r.top1Prob * 100).toFixed(1)}%, 여유 ${r.margin.toFixed(3)}`}
                        >
                          <span className="block font-mono text-[8px] text-slate-400">#{r.repeat}</span>
                          <span className={cn('num text-sm font-semibold', differs ? 'text-amber-800' : 'text-slate-800')}>{r.pred}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Chart + selected chip detail */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <Card className="p-5 sm:p-6 xl:col-span-6">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="eyebrow mb-1">Margin by chip</p>
              <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
                <Grid3X3 className="h-4 w-4 text-accent-teal" aria-hidden />
                칩별 평균 판정 여유
              </h3>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                같은 이미지에 대한 5회 읽기의 평균 (1등 확률 − 2등 확률). 0에 가까울수록 1·2등이 붙어 판정이 불안정합니다.
              </p>
            </div>
            <Badge tone="slate">이미지 #{image.image_id}</Badge>
          </div>
          <div className="mt-5 h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 8, left: -18, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#2a2a2a" vertical={false} />
                <XAxis dataKey="chip" tick={{ fontSize: 11, fill: '#b3b3b3' }} axisLine={false} tickLine={false} />
                <YAxis
                  domain={[0, 1]}
                  ticks={[0, 0.25, 0.5, 0.75, 1]}
                  tickFormatter={(v: number) => v.toFixed(2)}
                  tick={{ fontSize: 10, fill: '#8f8f8f' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: 'rgba(255, 255, 255, 0.06)' }}
                  content={<ChartTooltip formatter={(value: number) => Number(value).toFixed(4)} />}
                />
                <Bar dataKey="meanMargin" name="평균 판정 여유" radius={[8, 8, 8, 8]} maxBarSize={44}>
                  {chartData.map((entry) => (
                    <Cell key={entry.chip} fill={entry.selected ? '#1ed760' : '#4d4d4d'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-slate-500">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-accent-teal" /> 선택한 칩
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#4d4d4d]" /> 다른 칩
            </span>
            <span className="ml-auto font-mono text-slate-400">시나리오 {scenario.condition_id}</span>
          </div>
        </Card>

        <Card className="p-5 sm:p-6 xl:col-span-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="eyebrow mb-1">Selected chip</p>
              <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
                <Cpu className="h-4 w-4 text-accent-teal" aria-hidden />
                {selectedChip.label} 자세히 보기
              </h3>
            </div>
            <Badge tone={selectedChip.majority === image.true_label ? 'green' : 'red'}>
              다수결 {selectedChip.majority} · {selectedChip.majority === image.true_label ? '정답' : `오답 (정답 ${image.true_label})`}
            </Badge>
          </div>

          <div className="mt-4 overflow-hidden rounded-xl border border-slate-200">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-3 py-2 font-semibold">읽기</th>
                  <th className="px-3 py-2 font-semibold">예측</th>
                  <th className="px-3 py-2 text-right font-semibold">1등 확률</th>
                  <th className="px-3 py-2 text-right font-semibold">판정 여유</th>
                  <th className="px-3 py-2 text-right font-semibold">정답 여부</th>
                </tr>
              </thead>
              <tbody>
                {selectedChip.reads.map((r) => {
                  const differs = r.pred !== selectedChip.reads[0].pred;
                  return (
                    <tr key={r.repeat} className={cn('border-t border-slate-100', differs && 'bg-amber-50/70')}>
                      <td className="px-3 py-2 font-mono text-slate-500">#{r.repeat}</td>
                      <td className={cn('num px-3 py-2 text-base font-semibold', differs ? 'text-amber-800' : 'text-ink-900')}>{r.pred}</td>
                      <td className="num px-3 py-2 text-right text-slate-600">{pct(r.top1Prob, 2)}</td>
                      <td className="num px-3 py-2 text-right text-slate-600">{r.margin.toFixed(4)}</td>
                      <td className="px-3 py-2 text-right">
                        <span className={cn('font-semibold', r.pred === image.true_label ? 'text-teal-700' : 'text-rose-600')}>
                          {r.pred === image.true_label ? '정답' : '오답'}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
            <div className="rounded-xl bg-slate-50 px-3 py-2.5">
              <p className="text-[10px] text-slate-400">고정 오프셋 SD</p>
              <p className="num mt-1 text-sm font-semibold text-slate-800">{selectedChip.stats.realized_offset_sd_pct.toFixed(2)}%</p>
            </div>
            <div className="rounded-xl bg-slate-50 px-3 py-2.5">
              <p className="text-[10px] text-slate-400">평균 |오프셋|</p>
              <p className="num mt-1 text-sm font-semibold text-slate-800">{selectedChip.stats.realized_abs_offset_mean_pct.toFixed(2)}%</p>
            </div>
            <div className="rounded-xl bg-slate-50 px-3 py-2.5">
              <p className="text-[10px] text-slate-400">칩 생성 클리핑</p>
              <p className="num mt-1 text-sm font-semibold text-slate-800">
                {selectedChip.stats.device_clipped_cells.toLocaleString()} <span className="text-[10px] font-normal text-slate-400">셀</span>
              </p>
            </div>
            <div className="rounded-xl bg-slate-50 px-3 py-2.5">
              <p className="text-[10px] text-slate-400">읽기 1회 기대 클리핑</p>
              <p className="num mt-1 text-sm font-semibold text-slate-800">{selectedChip.stats.expected_read_clipped_cells_per_read.toFixed(1)} 셀</p>
            </div>
          </div>

          <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5">
            <p className="text-xs font-bold text-slate-800">왜 칩마다 결과가 다른가</p>
            <p className="mt-1.5 text-xs leading-6 text-slate-600">{explainDifference(mode, level)}</p>
          </div>
        </Card>
      </div>

      <InfoNote tone="slate" title="자료 출처와 범위">
        이 화면의 수치는 Python 연구 엔진이 검증 이미지 30장에 대해 생성한 <span className="font-mono">chip_lab.json</span>입니다. 여기의 6개 칩 일치율은
        비교 화면용 별도 칩 세트이며, 화면 4의 Gauge R&amp;R 분석은 10개 칩 × 5회 반복으로 계산한 다른 결과입니다. 모든 값은 가상 멤리스터 모델의
        시뮬레이션이며 실제 칩 측정이 아닙니다.
      </InfoNote>
    </div>
  );
}
