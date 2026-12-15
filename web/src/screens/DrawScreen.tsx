import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { Cpu, Eraser, Pencil, RefreshCw, Shuffle, Sparkles } from 'lucide-react';
import { Badge, Card, InfoNote, PixelImage, SectionTitle } from '../components/ui';
import { cn, DIFFICULTY_LABELS, MODE_LABELS, normalizeLevels, pct } from '../lib/format';
import {
  buildReadSession,
  createWebChip,
  plainFloatProbs,
  readSession,
  top2FromProbs,
  type ReadResult,
  type WebModel,
} from '../lib/memristor';
import { drawPixelsToCanvas, preprocessCanvas } from '../lib/mnist';
import { mixSeed, Mulberry32 } from '../lib/rng';
import type { Difficulty, GaugeImage, GaugeImagesFile, ManifestFile, ModelKey, ModelsFile } from '../lib/types';

const EMPTY_PIXELS = new Array<number>(784).fill(0);
const CANVAS_SIZE = 280;
const INK_WIDTH = 22;

interface HistoryItem {
  readNo: number;
  digit: number;
  margin: number;
}

interface SampleInfo {
  image_id: number;
  true_label: number;
  difficulty: Difficulty;
  clean_margin: number;
}

interface DrawScreenProps {
  modelsFile: ModelsFile;
  models: Record<ModelKey, WebModel>;
  gaugeImages: GaugeImagesFile;
  manifest: ManifestFile;
}

function SummaryChip({ label, value, tone }: { label: string; value: string; tone: 'teal' | 'amber' | 'slate' | 'blue' }) {
  const tones = {
    teal: 'border-teal-100 bg-teal-50/70 text-teal-900',
    amber: 'border-amber-100 bg-amber-50/70 text-amber-900',
    slate: 'border-slate-200 bg-slate-50 text-slate-700',
    blue: 'border-blue-100 bg-blue-50/70 text-blue-900',
  } as const;
  return (
    <div className={cn('rounded-xl border px-3.5 py-2.5', tones[tone])}>
      <p className="text-[10px] font-semibold uppercase tracking-[0.12em] opacity-60">{label}</p>
      <p className="num mt-1 text-[15px] font-semibold">{value}</p>
    </div>
  );
}

export function DrawScreen({ modelsFile, models, gaugeImages, manifest }: DrawScreenProps) {
  const levels = useMemo(() => normalizeLevels(modelsFile.spec.deviation_levels_pct), [modelsFile.spec.deviation_levels_pct]);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);

  const [pixels, setPixels] = useState<number[] | null>(null);
  const [sampleInfo, setSampleInfo] = useState<SampleInfo | null>(null);
  const [sampleStep, setSampleStep] = useState(0);
  const [modelKey, setModelKey] = useState<ModelKey>('baseline');
  const [devicePct, setDevicePct] = useState(5);
  const [readPct, setReadPct] = useState(5);
  const [chipSeed, setChipSeed] = useState<number>((manifest.config.seed >>> 0) || 1);
  const [readIndex, setReadIndex] = useState(0);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [result, setResult] = useState<{ value: ReadResult; readNo: number; seed: number } | null>(null);

  const model = models[modelKey];
  const deviceStd = devicePct / 100;
  const readStd = readPct / 100;
  const chip = useMemo(() => createWebChip(model, deviceStd, chipSeed), [model, deviceStd, chipSeed]);
  const session = useMemo(() => buildReadSession(model, chip, readStd), [model, chip, readStd]);

  const plainProbs = useMemo(() => (pixels ? plainFloatProbs(modelsFile.models.baseline, pixels) : null), [pixels, modelsFile]);
  const plainTop = useMemo(() => (plainProbs ? top2FromProbs(plainProbs) : null), [plainProbs]);
  const previewPixels = useMemo(() => (pixels ? pixels.map((v) => v * 255) : EMPTY_PIXELS), [pixels]);

  // Fill the drawing surface with black once on mount.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }, []);

  // Fresh read whenever the 28x28 input, chip, read noise, model, or read index changes.
  useEffect(() => {
    if (!pixels) {
      setResult(null);
      return;
    }
    const seed = mixSeed(chipSeed, Math.round(devicePct * 100), Math.round(readPct * 100), readIndex, modelKey === 'variation_aware' ? 2 : 1);
    const rng = new Mulberry32(seed);
    const value = readSession(session, pixels, rng);
    const readNo = readIndex + 1;
    setResult({ value, readNo, seed });
    const entry: HistoryItem = { readNo, digit: value.top1, margin: value.margin };
    setHistory((prev) => (readIndex === 0 ? [entry] : [...prev.slice(-11), entry]));
  }, [pixels, session, chipSeed, devicePct, readPct, readIndex, modelKey]);

  const getCanvasPoint = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const handlePointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    event.preventDefault();
    const canvas = event.currentTarget;
    canvas.setPointerCapture(event.pointerId);
    drawingRef.current = true;
    const point = getCanvasPoint(event);
    lastPointRef.current = point;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(point.x, point.y, INK_WIDTH / 2, 0, Math.PI * 2);
    ctx.fill();
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    event.preventDefault();
    const canvas = event.currentTarget;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const point = getCanvasPoint(event);
    const prev = lastPointRef.current ?? point;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = INK_WIDTH;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(point.x, point.y);
    ctx.stroke();
    lastPointRef.current = point;
  };

  const finishStroke = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const next = preprocessCanvas(canvas);
    const ink = next.reduce((sum, v) => sum + v, 0);
    if (ink < 0.05) {
      setPixels(null);
      setHistory([]);
      return;
    }
    setPixels(next);
    setSampleInfo(null);
    setReadIndex(0);
    setHistory([]);
  };

  const handlePointerUp = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    event.preventDefault();
    drawingRef.current = false;
    lastPointRef.current = null;
    finishStroke();
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    setPixels(null);
    setSampleInfo(null);
    setResult(null);
    setHistory([]);
    setReadIndex(0);
  };

  const loadSample = (difficulty: Difficulty) => {
    const pool: GaugeImage[] = gaugeImages.images.filter((img) => img.difficulty === difficulty);
    if (pool.length === 0) return;
    const image = pool[sampleStep % pool.length];
    setSampleStep((s) => s + 1);
    const canvas = canvasRef.current;
    if (canvas) drawPixelsToCanvas(canvas, image.pixels);
    setPixels(image.pixels.map((p) => p / 255));
    setSampleInfo({
      image_id: image.image_id,
      true_label: image.true_label,
      difficulty: image.difficulty,
      clean_margin: image.clean_margin,
    });
    setReadIndex(0);
    setHistory([]);
  };

  const newChip = () => {
    const next = mixSeed(chipSeed, 7919) || 1;
    setChipSeed(next);
    setReadIndex(0);
    setHistory([]);
  };

  const onDeviceChange = (value: number) => {
    setDevicePct(value);
    setReadIndex(0);
    setHistory([]);
  };
  const onReadChange = (value: number) => {
    setReadPct(value);
    setReadIndex(0);
    setHistory([]);
  };
  const onModelChange = (key: ModelKey) => {
    setModelKey(key);
    setReadIndex(0);
    setHistory([]);
  };

  const top1Prob = result?.value.probs[result.value.top1] ?? null;
  const top2Prob = result?.value.probs[result.value.top2] ?? null;
  const digitalDiffers = result && plainTop ? result.value.top1 !== plainTop.top1 : false;
  const deviceIdx = Math.max(0, levels.indexOf(devicePct));
  const readIdx = Math.max(0, levels.indexOf(readPct));

  return (
    <div className="space-y-6">
      <SectionTitle
        eyebrow="02 · Live inference"
        title="직접 그려서 AI 칩의 판정을 관찰하기"
        description="손글씨 숫자를 그리면 28×28 MNIST 형식으로 자동 정렬된 뒤, 브라우저에서 멤리스터 칩 추론이 실행됩니다. 읽기 편차를 바꾸거나 다시 읽기를 누르면 같은 그림에서도 판정이 어떻게 달라지는지 볼 수 있습니다."
        right={
          <div className="flex flex-wrap gap-2">
            <Badge tone="teal">Python과 동일 계산 · 허용 오차 검증</Badge>
            <Badge tone="slate">가상 모델</Badge>
          </div>
        }
      />

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Drawing pad */}
        <Card className="p-5 sm:p-6 xl:col-span-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="eyebrow mb-1">Input pad</p>
              <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
                <Pencil className="h-4 w-4 text-accent-teal" aria-hidden />
                손글씨 숫자 그리기
              </h3>
            </div>
            <button type="button" onClick={clearCanvas} className="btn-ghost !px-3 !py-1.5 text-xs">
              <Eraser className="h-3.5 w-3.5" aria-hidden /> 지우기
            </button>
          </div>

          <div className="mt-4 flex justify-center">
            <div className="relative w-full max-w-[320px]">
              <div className="absolute inset-0 -z-0 rounded-2xl bg-ink-950" aria-hidden />
              <canvas
                ref={canvasRef}
                width={CANVAS_SIZE}
                height={CANVAS_SIZE}
                aria-label="손글씨 숫자 입력 캔버스. 검은 배경에 흰색으로 숫자를 그리세요."
                className="relative z-10 aspect-square w-full cursor-crosshair touch-none select-none rounded-2xl border border-ink-800 bg-black shadow-inner"
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
              />
              <div className="pointer-events-none absolute inset-x-3 top-3 z-20 flex items-center justify-between">
                <span className="rounded-md bg-white/10 px-2 py-1 font-mono text-[10px] text-white/70 backdrop-blur">280 × 280 canvas</span>
                <span className="rounded-md bg-white/10 px-2 py-1 font-mono text-[10px] text-white/70 backdrop-blur">흰색 · 굵은 획</span>
              </div>
              {!pixels && (
                <div className="pointer-events-none absolute inset-0 z-20 flex flex-col items-center justify-center text-center">
                  <div className="rounded-2xl border border-dashed border-white/25 bg-black/30 px-5 py-4 backdrop-blur-[2px]">
                    <p className="text-sm font-semibold text-white/90">여기에 숫자를 그려 보세요</p>
                    <p className="mt-1 text-[11px] leading-5 text-white/50">0부터 9까지, 굵게 그려도 자동으로 축소됩니다.</p>
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
            <span className="text-[11px] font-semibold text-slate-400">검증 샘플 불러오기</span>
            {(['easy', 'normal', 'hard'] as Difficulty[]).map((d) => (
              <button key={d} type="button" onClick={() => loadSample(d)} className="chip-btn chip-btn-idle">
                {DIFFICULTY_LABELS[d]}
              </button>
            ))}
          </div>

          {sampleInfo && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] text-slate-600">
              <span>
                불러온 검증 이미지 #{sampleInfo.image_id} · 정답 <b className="text-ink-900">{sampleInfo.true_label}</b> · {DIFFICULTY_LABELS[sampleInfo.difficulty]}
              </span>
              <span className="num text-slate-400">clean margin {sampleInfo.clean_margin.toFixed(3)}</span>
            </div>
          )}

          <div className="mt-5 flex items-center gap-4 rounded-2xl border border-slate-200 bg-slate-50/70 p-3.5">
            <PixelImage pixels={previewPixels} size={72} className="border-slate-300" label="전처리된 28×28 입력 이미지" />
            <div className="min-w-0">
              <p className="text-xs font-bold text-slate-800">전처리된 28×28 입력</p>
              <p className="mt-1 text-[11px] leading-5 text-slate-500">
                캔버스의 숫자를 잘라 가장 긴 변을 20px로 맞추고, 무게중심을 중앙에 놓아 MNIST 형식으로 만듭니다.
                이 784개 픽셀 값이 그대로 입력 전압이 됩니다.
              </p>
            </div>
          </div>

          {result && pixels && (
            <div className="mt-4 flex flex-wrap gap-2">
              <button type="button" onClick={() => setReadIndex((i) => i + 1)} className="btn-secondary !px-3 !py-2 text-xs">
                <Shuffle className="h-3.5 w-3.5" aria-hidden /> 새 읽기 잡음으로 한 번 더
              </button>
            </div>
          )}
        </Card>

        {/* Result */}
        <div className="space-y-5 xl:col-span-7">
          <Card className="relative overflow-hidden p-5 sm:p-6">
            {!result || !pixels ? (
              <div className="flex min-h-[360px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-200 bg-slate-50/50 px-6 py-12 text-center">
                <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-[#1f1f1f] text-slate-300 shadow-sm">
                  <Pencil className="h-6 w-6" aria-hidden />
                </div>
                <h3 className="mt-4 text-[18px] font-semibold leading-[1.3] text-ink-900">아직 판정할 그림이 없습니다</h3>
                <p className="mt-2 max-w-sm text-sm leading-6 text-slate-500">
                  왼쪽 캔버스에 숫자를 그리거나 검증 샘플을 불러오면, 이곳에 10개 숫자의 점수·1등과 2등의 차이·판정 이력이 나타납니다.
                </p>
                <div className="mt-5 grid w-full max-w-md grid-cols-3 gap-2 text-left">
                  {[
                    ['1', '그리기', '숫자를 그리면 자동 전처리'],
                    ['2', '읽기', '새 읽기 잡음으로 추론'],
                    ['3', '비교', '다시 읽기로 흔들림 확인'],
                  ].map(([n, t, d]) => (
                    <div key={n} className="rounded-xl border border-slate-200 bg-[#1f1f1f] p-3">
                      <span className="font-mono text-[10px] font-semibold text-accent-teal">STEP {n}</span>
                      <p className="mt-1 text-xs font-bold text-slate-800">{t}</p>
                      <p className="mt-0.5 text-[10px] leading-4 text-slate-500">{d}</p>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="animate-fadeUp">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <p className="eyebrow mb-1">Chip verdict</p>
                    <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
                      <Cpu className="h-4 w-4 text-accent-teal" aria-hidden />
                      이번 읽기의 판정
                    </h3>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <Badge tone="blue">읽기 #{result.readNo}</Badge>
                    <Badge tone={modelKey === 'baseline' ? 'slate' : 'amber'}>{modelKey === 'baseline' ? '기준 모델' : '편차 고려 학습'}</Badge>
                    <Badge tone="green">새 읽기 잡음</Badge>
                  </div>
                </div>

                <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-[190px_1fr]">
                  <div className="flex flex-col items-center justify-center rounded-2xl border border-slate-200 bg-gradient-to-b from-slate-50 to-[#181818] px-5 py-6 text-center">
                    <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-slate-400">예측 숫자</p>
                    <p className="num mt-1 text-[86px] font-semibold leading-none tracking-tighter text-ink-900">{result.value.top1}</p>
                    <p className="mt-3 text-xs text-slate-500">
                      1등 확률 <span className="num font-semibold text-accent-teal">{pct(result.value.s1, 1)}</span>
                    </p>
                    {plainTop && (
                      <div className={cn('mt-3 rounded-lg border px-2.5 py-1.5 text-[11px]', digitalDiffers ? 'border-amber-200 bg-amber-50 text-amber-900' : 'border-slate-200 bg-[#1f1f1f] text-slate-500')}>
                        디지털 float 기준 <b className="num">{plainTop.top1}</b>
                        {digitalDiffers ? ' · 판정이 다릅니다' : ' · 판정 일치'}
                      </div>
                    )}
                  </div>

                  <div className="min-w-0">
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      <SummaryChip label="1등 숫자" value={`${result.value.top1}번`} tone="teal" />
                      <SummaryChip label="2등 숫자" value={`${result.value.top2}번`} tone="amber" />
                      <SummaryChip label="1등 점수" value={pct(result.value.s1, 2)} tone="slate" />
                      <SummaryChip label="2등 점수" value={pct(result.value.s2, 2)} tone="slate" />
                    </div>

                    <div className="mt-3 rounded-2xl border border-teal-100 bg-teal-50/60 px-4 py-3">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <span className="text-xs font-semibold text-teal-900">판정 여유 = 1등 점수 − 2등 점수</span>
                        <span className="num text-xl font-semibold text-teal-900">{result.value.margin.toFixed(4)}</span>
                      </div>
                      <p className="mt-1 font-mono text-[11px] text-teal-800/70">
                        {result.value.s1.toFixed(4)} − {result.value.s2.toFixed(4)} = {result.value.margin.toFixed(4)}
                      </p>
                    </div>

                    <div className="mt-4 space-y-1.5">
                      {result.value.probs.map((prob, digit) => {
                        const isTop1 = digit === result.value.top1;
                        const isTop2 = digit === result.value.top2;
                        return (
                          <div key={digit} className="flex items-center gap-2.5">
                            <span
                              className={cn(
                                'num flex h-6 w-6 items-center justify-center rounded-md text-[11px] font-semibold',
                                isTop1 ? 'bg-accent-teal text-white' : isTop2 ? 'bg-amber-100 text-amber-900' : 'bg-slate-100 text-slate-500',
                              )}
                            >
                              {digit}
                            </span>
                            <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-100">
                              <div
                                className={cn('h-full rounded-full transition-all duration-300', isTop1 ? 'bg-accent-teal' : isTop2 ? 'bg-amber-400' : 'bg-slate-300')}
                                style={{ width: `${Math.max(prob * 100, prob > 0 ? 1 : 0)}%` }}
                              />
                            </div>
                            <span className={cn('num w-12 text-right text-[11px]', isTop1 || isTop2 ? 'font-semibold text-slate-800' : 'text-slate-400')}>
                              {pct(prob, 1)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>

                {/* Read history */}
                <div className="mt-5 rounded-2xl border border-slate-200 bg-slate-50/70 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="text-xs font-bold text-slate-800">읽기 이력</p>
                      <p className="mt-0.5 text-[11px] text-slate-500">같은 그림과 같은 칩에서도 읽을 때마다 새 잡음이 더해집니다.</p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setReadIndex((i) => i + 1)}
                      className="btn-teal !px-3.5 !py-2 text-xs"
                    >
                      <RefreshCw className="h-3.5 w-3.5" aria-hidden /> 다시 읽기
                    </button>
                  </div>
                  <div className="mt-3 flex flex-wrap gap-2">
                    {history.map((h) => {
                      const unstable = history[0] && h.digit !== history[0].digit;
                      return (
                        <div
                          key={h.readNo}
                          className={cn(
                            'min-w-[72px] rounded-xl border px-2.5 py-2 text-center',
                            unstable ? 'border-amber-300 bg-amber-50' : 'border-slate-200 bg-[#1f1f1f]',
                          )}
                        >
                          <p className="font-mono text-[9px] uppercase tracking-wider text-slate-400">#{h.readNo}</p>
                          <p className={cn('num text-lg font-semibold leading-tight', unstable ? 'text-amber-800' : 'text-ink-900')}>{h.digit}</p>
                          <p className="num text-[10px] text-slate-400">m {h.margin.toFixed(3)}</p>
                        </div>
                      );
                    })}
                  </div>
                  {history.length > 1 && history.some((h) => h.digit !== history[0].digit) && (
                    <p className="mt-2.5 flex items-center gap-1.5 text-[11px] font-medium text-amber-800">
                      <Sparkles className="h-3.5 w-3.5" aria-hidden />
                      같은 입력인데 판정이 바뀌었습니다. 이것이 읽기 편차에 의한 판정 흔들림입니다.
                    </p>
                  )}
                </div>
              </div>
            )}
          </Card>
        </div>
      </div>

      {/* Controls */}
      <Card className="p-5 sm:p-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <p className="eyebrow mb-1">Chip & variation controls</p>
            <h3 className="text-[18px] font-semibold leading-[1.3] text-ink-900">칩과 편차 조건 바꾸기</h3>
            <p className="mt-1 text-sm leading-6 text-slate-500">
              편차 크기는 전도도에 곱하는 상대 표준편차 ε의 표준편차(%)입니다. 전도도 범위 1.4–3.5 mS에 대한 %가 아닙니다.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <div className="inline-flex rounded-full bg-[#121212] p-1">
              {(
                [
                  ['baseline', '기준 모델'],
                  ['variation_aware', '편차 고려 학습'],
                ] as Array<[ModelKey, string]>
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => onModelChange(key)}
                  className={cn(
                    'rounded-full px-3.5 py-1.5 text-xs font-bold transition',
                    modelKey === key ? 'bg-[#2a2a2a] text-white shadow-sm' : 'text-slate-500 hover:text-white',
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
            <button type="button" onClick={newChip} className="btn-secondary !px-3 !py-2 text-xs">
              <Cpu className="h-3.5 w-3.5" aria-hidden /> 새 칩 생성
            </button>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-3">
          {/* Read noise */}
          <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4">
            <div className="flex items-center justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">{MODE_LABELS.read}</p>
                <p className="text-[11px] text-slate-500">읽을 때마다 새로 생기는 잡음</p>
              </div>
              <span className="num rounded-lg border border-teal-200 bg-[#1f1f1f] px-2.5 py-1 text-sm font-semibold text-accent-teal">{readPct}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={levels.length - 1}
              step={1}
              value={readIdx}
              onChange={(e) => onReadChange(levels[Number(e.target.value)])}
              className="lab-range mt-4"
              aria-label="읽기 편차 수준"
            />
            <div className="mt-2 flex justify-between font-mono text-[10px] text-slate-400">
              {levels.map((l) => (
                <span key={l} className={cn(readPct === l && 'font-semibold text-accent-teal')}>
                  {l}
                </span>
              ))}
            </div>
            <p className="mt-3 text-[11px] leading-5 text-slate-500">소자 간 편차는 그대로 두고 읽기 잡음만 바꿉니다. 같은 칩에서 반복 읽기의 흔들림을 봅니다.</p>
          </div>

          {/* Device noise */}
          <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4">
            <div className="flex items-center justify-between gap-2">
              <div>
                <p className="text-sm font-bold text-slate-800">{MODE_LABELS.device}</p>
                <p className="text-[11px] text-slate-500">칩을 만들 때 한 번 고정되는 잡음</p>
              </div>
              <span className="num rounded-lg border border-amber-200 bg-[#1f1f1f] px-2.5 py-1 text-sm font-semibold text-accent-amber">{devicePct}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={levels.length - 1}
              step={1}
              value={deviceIdx}
              onChange={(e) => onDeviceChange(levels[Number(e.target.value)])}
              className="lab-range amber mt-4"
              aria-label="소자 간 편차 수준"
            />
            <div className="mt-2 flex justify-between font-mono text-[10px] text-slate-400">
              {levels.map((l) => (
                <span key={l} className={cn(devicePct === l && 'font-semibold text-accent-amber')}>
                  {l}
                </span>
              ))}
            </div>
            <p className="mt-3 text-[11px] leading-5 text-slate-500">편차 수준을 바꾸면 같은 칩 시드에서 고정 오프셋의 크기만 바뀝니다. "새 칩 생성"은 다른 오프셋 배치를 만듭니다.</p>
          </div>

          {/* Chip state */}
          <div className="rounded-2xl border border-slate-200 bg-[#1f1f1f] p-4">
            <div className="flex items-center justify-between gap-2">
              <p className="text-sm font-bold text-slate-800">현재 가상 칩</p>
              <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-[10px] text-slate-500">seed {chipSeed.toString(16).toUpperCase().slice(0, 8)}</span>
            </div>
            <div className="mt-3 grid grid-cols-2 gap-2">
              <div className="rounded-xl bg-slate-50 px-3 py-2.5">
                <p className="text-[10px] text-slate-500">고정 전도도 오프셋 SD</p>
                <p className="num mt-1 text-sm font-semibold text-slate-800">{chip.realizedOffsetSdPct.toFixed(2)}%</p>
              </div>
              <div className="rounded-xl bg-slate-50 px-3 py-2.5">
                <p className="text-[10px] text-slate-500">칩 생성 클리핑</p>
                <p className="num mt-1 text-sm font-semibold text-slate-800">
                  {chip.clippedCells.toLocaleString()} <span className="text-[10px] font-normal text-slate-400">/ {chip.totalCells.toLocaleString()} 셀</span>
                </p>
              </div>
              <div className="rounded-xl bg-slate-50 px-3 py-2.5">
                <p className="text-[10px] text-slate-500">읽기 1회 기대 클리핑</p>
                <p className="num mt-1 text-sm font-semibold text-slate-800">{session.expectedReadClippedCells.toFixed(1)} 셀</p>
              </div>
              <div className="rounded-xl bg-slate-50 px-3 py-2.5">
                <p className="text-[10px] text-slate-500">이번 읽기 판정 여유</p>
                <p className="num mt-1 text-sm font-semibold text-slate-800">{result ? result.value.margin.toFixed(4) : '—'}</p>
              </div>
            </div>
            <p className="mt-3 text-[11px] leading-5 text-slate-500">
              전도도는 64단계로 양자화되고, 1.4–3.5 mS를 벗어나는 값은 경계로 잘립니다. 칩 생성 클리핑은 실제 셀 수, 읽기 클리핑은 기대 셀 수입니다.
            </p>
          </div>
        </div>
      </Card>

      <InfoNote tone="slate" title="이 화면의 계산에 대해">
        추론은 Python에서 내보낸 반올림된 모델 가중치와 같은 멤리스터 방정식으로 브라우저에서 실행됩니다. 같은 입력·시드에서 Python과 웹의
        확률·로짓·판정 여유가 허용 오차 안에 일치하는지 자동 테스트로 확인합니다. 손글씨 전처리는 MNIST 스타일(20×20 상자, 무게중심 정렬)이며
        실제 칩 측정이 아니라 가상 모델 시뮬레이션입니다. 읽기 이력은 브라우저에서 방금 계산한 값이며, 실험 1~4의 논문 수치는 Python이
        생성한 별도 JSON 결과입니다.
      </InfoNote>
    </div>
  );
}
