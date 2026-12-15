import { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BarChart3,
  Cpu,
  Database,
  Layers,
  PenLine,
  RefreshCw,
  ShieldAlert,
  Zap,
  type LucideIcon,
} from 'lucide-react';
import { Card } from './components/ui';
import { cn } from './lib/format';
import { buildWebModels } from './lib/memristor';
import { ChipCompareScreen } from './screens/ChipCompareScreen';
import { DrawScreen } from './screens/DrawScreen';
import { HealthScreen } from './screens/HealthScreen';
import { PrincipleScreen } from './screens/PrincipleScreen';
import { ResultsScreen } from './screens/ResultsScreen';
import type {
  ChipLabFile,
  ExperimentsFile,
  GaugeImagesFile,
  ManifestFile,
  ModelsFile,
} from './lib/types';

type ScreenKey = 'principle' | 'draw' | 'compare' | 'health' | 'results';
type WebModels = ReturnType<typeof buildWebModels>;

interface ScreenDef {
  id: ScreenKey;
  num: string;
  label: string;
  shortLabel: string;
  sub: string;
  icon: LucideIcon;
}

const SCREENS: ScreenDef[] = [
  { id: 'principle', num: '01', label: '멤리스터 계산 원리', shortLabel: '계산 원리', sub: '옴의 법칙 · 차동 쌍 · 교차 어레이', icon: Zap },
  { id: 'draw', num: '02', label: '직접 AI 판정', shortLabel: '직접 판정', sub: '손글씨 그리기 · 실시간 추론', icon: PenLine },
  { id: 'compare', num: '03', label: '칩 비교', shortLabel: '칩 비교', sub: '6개 가상 칩 × 30장 이미지', icon: Layers },
  { id: 'health', num: '04', label: 'AI 칩 건강검진', shortLabel: '건강검진', sub: 'Gauge R&R · κ · 블라인드 진단', icon: Activity },
  { id: 'results', num: '05', label: '연구 결과', shortLabel: '연구 결과', sub: '실험 1~4 · 최종 평가 · 보류', icon: BarChart3 },
];

const SCREEN_IDS = SCREENS.map((s) => s.id);

function readScreenFromHash(): ScreenKey {
  const raw = window.location.hash.replace(/^#\/?/, '').split(/[/?]/)[0];
  return (SCREEN_IDS as string[]).includes(raw) ? (raw as ScreenKey) : 'principle';
}

interface LoadedData {
  manifest: ManifestFile;
  modelsFile: ModelsFile;
  models: WebModels;
  experiments: ExperimentsFile;
  gaugeImages: GaugeImagesFile;
  chipLab: ChipLabFile;
}

async function fetchJson<T>(url: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(url, { signal, cache: 'no-cache' });
  if (!response.ok) throw new Error(`HTTP ${response.status} — ${url}`);
  return (await response.json()) as T;
}

function formatGeneratedAt(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-3">
      <div className={cn('flex shrink-0 items-center justify-center rounded-xl bg-accent-teal text-ink-950 shadow-lg shadow-teal-950/30', compact ? 'h-8 w-8' : 'h-10 w-10')}>
        <Cpu className={compact ? 'h-4 w-4' : 'h-5 w-5'} aria-hidden />
      </div>
      <div className="min-w-0">
        <p className="font-mono text-[9px] font-semibold uppercase tracking-[0.2em] text-teal-300">Memristor AI</p>
        <p className={cn('font-bold leading-tight text-white', compact ? 'text-sm' : 'text-[16px]')}>Gauge Lab</p>
      </div>
    </div>
  );
}

export default function App() {
  const [screen, setScreen] = useState<ScreenKey>(() => readScreenFromHash());
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<LoadedData | null>(null);
  const [retryKey, setRetryKey] = useState(0);

  useEffect(() => {
    const onHash = () => setScreen(readScreenFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, [screen]);

  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;
    setStatus('loading');
    setError(null);

    const dataUrl = (name: string) => new URL(`data/${name}`, window.location.href).toString();
    (async () => {
      try {
        const [manifest, modelsFile, experiments, gaugeImages, chipLab] = await Promise.all([
          fetchJson<ManifestFile>(dataUrl('manifest.json'), controller.signal),
          fetchJson<ModelsFile>(dataUrl('models.json'), controller.signal),
          fetchJson<ExperimentsFile>(dataUrl('experiments.json'), controller.signal),
          fetchJson<GaugeImagesFile>(dataUrl('gauge_images.json'), controller.signal),
          fetchJson<ChipLabFile>(dataUrl('chip_lab.json'), controller.signal),
        ]);
        const models = buildWebModels(modelsFile);
        if (cancelled) return;
        setData({ manifest, modelsFile, models, experiments, gaugeImages, chipLab });
        setStatus('ready');
      } catch (err) {
        if (cancelled || (err instanceof DOMException && err.name === 'AbortError')) return;
        setError(err instanceof Error ? err.message : '알 수 없는 오류가 발생했습니다.');
        setStatus('error');
      }
    })();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [retryKey]);

  const current = SCREENS.find((s) => s.id === screen) ?? SCREENS[0];
  const currentIndex = SCREENS.findIndex((s) => s.id === current.id);
  const prev = currentIndex > 0 ? SCREENS[currentIndex - 1] : null;
  const next = currentIndex < SCREENS.length - 1 ? SCREENS[currentIndex + 1] : null;

  const navigate = (key: ScreenKey) => {
    if (key === screen) {
      window.scrollTo({ top: 0, behavior: 'smooth' });
      return;
    }
    setScreen(key);
    if (window.location.hash !== `#/${key}`) {
      window.location.hash = `/${key}`;
    }
  };

  const generatedLabel = useMemo(() => (data ? formatGeneratedAt(data.manifest.generated_at) : null), [data]);

  return (
    <div className="min-h-screen bg-lab-bg lg:flex">
      {/* Desktop sidebar */}
      <aside className="sidebar-grid fixed inset-y-0 left-0 z-40 hidden w-[272px] flex-col border-r border-white/5 bg-ink-950 text-white lg:flex">
        <div className="px-5 pb-5 pt-6">
          <Brand />
          <p className="mt-3.5 text-[11px] leading-5 text-slate-400">
            멤리스터 기반 AI 반도체의 <span className="font-semibold text-slate-200">판정 불안정성</span>을 분석하는 연구 시뮬레이터
          </p>
        </div>

        <nav className="scrollbar-thin flex-1 space-y-1 overflow-y-auto px-3 py-1" aria-label="연구 화면">
          <p className="px-3 pb-2 font-mono text-[9px] font-semibold uppercase tracking-[0.18em] text-slate-600">Research modules</p>
          {SCREENS.map((s) => {
            const active = s.id === screen;
            const Icon = s.icon;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => navigate(s.id)}
                aria-current={active ? 'page' : undefined}
                className={cn(
                  'group relative flex w-full items-start gap-3 rounded-xl px-3 py-2.5 text-left transition',
                  active ? 'bg-white/[0.09] text-white shadow-inner' : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-100',
                )}
              >
                {active && <span className="absolute left-0 top-2.5 h-[calc(100%-20px)] w-[3px] rounded-r-full bg-teal-400" aria-hidden />}
                <span className={cn('mt-0.5 font-mono text-[10px] font-semibold', active ? 'text-teal-300' : 'text-slate-600 group-hover:text-slate-400')}>
                  {s.num}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="flex items-center gap-2 text-[13px] font-semibold leading-5">
                    <Icon className={cn('h-4 w-4 shrink-0', active ? 'text-teal-300' : 'text-slate-500 group-hover:text-slate-300')} aria-hidden />
                    {s.label}
                  </span>
                  <span className={cn('mt-0.5 block pl-6 text-[10px] leading-4', active ? 'text-slate-400' : 'text-slate-600 group-hover:text-slate-500')}>
                    {s.sub}
                  </span>
                </span>
              </button>
            );
          })}
        </nav>

        <div className="space-y-3 border-t border-white/10 px-5 py-4">
          <div className="flex items-start gap-2 rounded-xl border border-amber-400/20 bg-amber-400/10 px-3 py-2.5 text-[10px] leading-4 text-amber-200">
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span>
              실제 칩 측정이 아닌 <b className="font-semibold text-amber-100">가상 모델 시뮬레이션</b>입니다.
            </span>
          </div>
          <div className="space-y-1 font-mono text-[10px] leading-4 text-slate-500">
            <p>G: 1.4–3.5 mS · 64 levels</p>
            <p>deviation: 0/1/2/5/10/20%</p>
            <p>MNIST: 50k / 10k / 10k</p>
          </div>
          {data && (
            <p className="font-mono text-[9px] leading-4 text-slate-600">
              v{data.manifest.version} · data {data.manifest.fingerprint}
              <br />
              generated {generatedLabel}
            </p>
          )}
        </div>
      </aside>

      {/* Main column */}
      <div className="flex min-h-screen min-w-0 flex-1 flex-col lg:pl-[272px]">
        {/* Mobile header */}
        <header className="sticky top-0 z-40 border-b border-white/10 bg-ink-950 text-white lg:hidden">
          <div className="flex items-center justify-between gap-3 px-4 pb-2 pt-3">
            <Brand compact />
            <span className="rounded-full border border-amber-400/25 bg-amber-400/10 px-2.5 py-1 text-[10px] font-semibold text-amber-200">
              가상 모델 시뮬레이션
            </span>
          </div>
          <nav className="scrollbar-thin flex gap-1 overflow-x-auto px-3 pb-2.5" aria-label="연구 화면 모바일 탭">
            {SCREENS.map((s) => {
              const active = s.id === screen;
              const Icon = s.icon;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => navigate(s.id)}
                  aria-current={active ? 'page' : undefined}
                  className={cn(
                    'inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition',
                    active ? 'bg-white/10 text-white' : 'text-slate-400 hover:bg-white/5 hover:text-slate-200',
                  )}
                >
                  <Icon className={cn('h-3.5 w-3.5', active ? 'text-teal-300' : 'text-slate-500')} aria-hidden />
                  {s.shortLabel}
                </button>
              );
            })}
          </nav>
        </header>

        {/* Status bar */}
        <div className="border-b border-slate-200/70 bg-white/60 backdrop-blur lg:sticky lg:top-0 lg:z-30">
          <div className="mx-auto flex w-full max-w-[1480px] flex-wrap items-center justify-between gap-2 px-4 py-3 sm:px-6 lg:px-8">
            <div className="flex min-w-0 items-center gap-2 text-[11px]">
              <span className="hidden font-mono uppercase tracking-[0.14em] text-slate-400 sm:inline">Research dashboard</span>
              <span className="hidden text-slate-300 sm:inline">/</span>
              <span className="truncate font-semibold text-slate-700">
                <span className="mr-1.5 font-mono text-[10px] text-slate-400">{current.num}</span>
                {current.label}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="hidden items-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-2.5 py-1 text-[10px] font-semibold text-rose-700 sm:inline-flex">
                <ShieldAlert className="h-3 w-3" aria-hidden />
                실제 칩 측정 아님
              </span>
              {data && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-2.5 py-1 font-mono text-[10px] text-slate-500">
                  <Database className="h-3 w-3" aria-hidden />
                  Python JSON · {generatedLabel}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Content */}
        <main className="mx-auto w-full max-w-[1480px] flex-1 px-4 pb-10 pt-5 sm:px-6 lg:px-8 lg:pt-7">
          {status === 'loading' && (
            <Card className="mx-auto mt-10 max-w-xl p-8 text-center sm:p-10">
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-teal-50 text-accent-teal">
                <RefreshCw className="h-6 w-6 animate-spin" aria-hidden />
              </div>
              <h2 className="mt-4 text-base font-bold text-ink-900">연구 데이터를 불러오는 중입니다</h2>
              <p className="mt-2 text-sm leading-6 text-slate-500">
                Python이 생성한 모델 가중치와 실험 결과 JSON을 읽고 있습니다.
                <br />
                manifest · models · experiments · gauge_images · chip_lab
              </p>
            </Card>
          )}

          {status === 'error' && (
            <Card className="mx-auto mt-10 max-w-xl p-8 text-center sm:p-10">
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-rose-50 text-accent-red">
                <AlertTriangle className="h-6 w-6" aria-hidden />
              </div>
              <h2 className="mt-4 text-base font-bold text-ink-900">연구 데이터를 불러오지 못했습니다</h2>
              <p className="mt-2 text-sm leading-6 text-slate-500">
                {error ?? '네트워크 오류가 발생했습니다.'}
              </p>
              <p className="mt-2 text-xs leading-5 text-slate-400">
                먼저 <span className="font-mono">python -m memristor_ai.cli export-web</span>으로 <span className="font-mono">web/public/data</span>를 생성한 뒤{' '}
                <span className="font-mono">npm run dev</span>로 개발 서버를 실행했는지 확인하세요. 파일을 직접 열면 브라우저가 JSON을 읽지 못합니다.
              </p>
              <button type="button" onClick={() => setRetryKey((k) => k + 1)} className="btn-teal mx-auto mt-5 !px-4 !py-2 text-sm">
                <RefreshCw className="h-4 w-4" aria-hidden /> 다시 불러오기
              </button>
            </Card>
          )}

          {status === 'ready' && data && (
            <>
              <div key={screen} className="animate-fadeUp">
                {screen === 'principle' && <PrincipleScreen modelsFile={data.modelsFile} />}
                {screen === 'draw' && (
                  <DrawScreen
                    modelsFile={data.modelsFile}
                    models={data.models}
                    gaugeImages={data.gaugeImages}
                    manifest={data.manifest}
                  />
                )}
                {screen === 'compare' && <ChipCompareScreen chipLab={data.chipLab} gaugeImages={data.gaugeImages} />}
                {screen === 'health' && <HealthScreen experiments={data.experiments} />}
                {screen === 'results' && <ResultsScreen experiments={data.experiments} manifest={data.manifest} />}
              </div>

              {/* Screen pager */}
              <div className="mt-8 flex flex-col-reverse gap-3 border-t border-slate-200/80 pt-5 sm:flex-row sm:items-center sm:justify-between">
                {prev ? (
                  <button
                    type="button"
                    onClick={() => navigate(prev.id)}
                    className="group flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-left shadow-sm transition hover:border-slate-300 hover:bg-slate-50"
                  >
                    <ArrowLeft className="h-4 w-4 text-slate-400 transition group-hover:-translate-x-0.5 group-hover:text-ink-900" aria-hidden />
                    <span>
                      <span className="block text-[10px] text-slate-400">이전 화면 · {prev.num}</span>
                      <span className="block text-xs font-semibold text-slate-700">{prev.label}</span>
                    </span>
                  </button>
                ) : (
                  <span className="hidden sm:block" />
                )}
                {next ? (
                  <button
                    type="button"
                    onClick={() => navigate(next.id)}
                    className="group flex items-center gap-3 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-right shadow-sm transition hover:border-slate-300 hover:bg-slate-50 sm:ml-auto"
                  >
                    <span>
                      <span className="block text-[10px] text-slate-400">다음 화면 · {next.num}</span>
                      <span className="block text-xs font-semibold text-slate-700">{next.label}</span>
                    </span>
                    <ArrowRight className="h-4 w-4 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-ink-900" aria-hidden />
                  </button>
                ) : (
                  <span className="hidden sm:block" />
                )}
              </div>
            </>
          )}
        </main>

        {/* Footer */}
        <footer className="border-t border-slate-200/70 bg-white/40">
          <div className="mx-auto flex w-full max-w-[1480px] flex-col gap-2 px-4 py-4 text-[10px] leading-5 text-slate-400 sm:px-6 lg:flex-row lg:items-center lg:justify-between lg:px-8">
            <p className="max-w-4xl">
              Memristor AI Gauge Lab · 고등학생 4인 연구팀 연구 시뮬레이터. 모든 결과는 MNIST 데이터와 가상 멤리스터 모델로 만든 시뮬레이션이며 실제
              반도체 칩 측정값이 아닙니다. 전도도 범위·64단계·편차 수준·학습 조건은 연구 계획서 기반의 잠정 설정값입니다.
            </p>
            {data && (
              <p className="shrink-0 font-mono text-[10px]">
                v{data.manifest.version} · fingerprint {data.manifest.fingerprint}
              </p>
            )}
          </div>
        </footer>
      </div>
    </div>
  );
}
