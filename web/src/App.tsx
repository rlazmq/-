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
      <div className={cn('flex shrink-0 items-center justify-center rounded-full bg-accent-teal text-black', compact ? 'h-8 w-8' : 'h-10 w-10')}>
        <Cpu className={compact ? 'h-4 w-4' : 'h-5 w-5'} aria-hidden />
      </div>
      <div className="min-w-0">
        <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-[#b3b3b3]">Memristor AI</p>
        <p className={cn('font-bold leading-tight tracking-[-0.01em] text-white', compact ? 'text-sm' : 'text-[18px]')}>Gauge Lab</p>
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
      <aside className="fixed inset-y-0 left-0 z-40 hidden w-[272px] flex-col border-r border-white/[0.06] bg-[#121212] text-white lg:flex">
        <div className="px-5 pb-5 pt-6">
          <Brand />
          <p className="mt-4 text-xs leading-5 text-[#b3b3b3]">
            멤리스터 기반 AI 반도체의 <span className="font-bold text-white">판정 불안정성</span>을 분석하는 연구 시뮬레이터
          </p>
        </div>

        <nav className="scrollbar-thin flex-1 space-y-1 overflow-y-auto px-3 py-1" aria-label="연구 화면">
          <p className="px-3 pb-2 text-[10px] font-bold uppercase tracking-[0.16em] text-[#7c7c7c]">Research modules</p>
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
                  'group relative flex w-full items-start gap-3 rounded-lg px-3 py-2.5 text-left transition',
                  active ? 'bg-[#1f1f1f] text-white' : 'text-[#b3b3b3] hover:bg-[#181818] hover:text-white',
                )}
              >
                <span className={cn('mt-0.5 text-[10px] font-bold', active ? 'text-accent-teal' : 'text-[#7c7c7c] group-hover:text-[#b3b3b3]')}>
                  {s.num}
                </span>
                <span className="min-w-0 flex-1">
                  <span className={cn('flex items-center gap-2 text-sm leading-5', active ? 'font-bold' : 'font-normal')}>
                    <Icon className={cn('h-4 w-4 shrink-0', active ? 'text-accent-teal' : 'text-[#7c7c7c] group-hover:text-white')} aria-hidden />
                    {s.label}
                  </span>
                  <span className={cn('mt-0.5 block pl-6 text-[10px] leading-4', active ? 'text-[#b3b3b3]' : 'text-[#7c7c7c] group-hover:text-[#b3b3b3]')}>
                    {s.sub}
                  </span>
                </span>
              </button>
            );
          })}
        </nav>

        <div className="space-y-3 border-t border-white/[0.06] px-5 py-4">
          <div className="flex items-start gap-2 rounded-lg bg-[#1f1f1f] px-3 py-2.5 text-[10px] leading-4 text-[#ffc56b]">
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
            <span>
              실제 칩 측정이 아닌 <b className="font-bold text-accent-amber">가상 모델 시뮬레이션</b>입니다.
            </span>
          </div>
          <div className="space-y-1 text-[10px] leading-4 text-[#7c7c7c]">
            <p>G: 1.4–3.5 mS · 64 levels</p>
            <p>deviation: 0/1/2/5/10/20%</p>
            <p>MNIST: 50k / 10k / 10k</p>
          </div>
          {data && (
            <p className="text-[9px] leading-4 text-[#6a6a6a]">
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
        <header className="sticky top-0 z-40 border-b border-white/[0.06] bg-[#121212] text-white lg:hidden">
          <div className="flex items-center justify-between gap-3 px-4 pb-2 pt-3">
            <Brand compact />
            <span className="rounded-full bg-[#1f1f1f] px-2.5 py-1 text-[10px] font-semibold text-[#ffc56b]">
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
                    'inline-flex shrink-0 items-center gap-1.5 rounded-full px-3.5 py-2 text-xs font-bold transition',
                    active ? 'bg-accent-teal text-black' : 'text-[#b3b3b3] hover:bg-[#1f1f1f] hover:text-white',
                  )}
                >
                  <Icon className={cn('h-3.5 w-3.5', active ? 'text-black' : 'text-[#7c7c7c]')} aria-hidden />
                  {s.shortLabel}
                </button>
              );
            })}
          </nav>
        </header>

        {/* Status bar */}
        <div className="border-b border-white/[0.06] bg-[#121212]/90 backdrop-blur lg:sticky lg:top-0 lg:z-30">
          <div className="mx-auto flex w-full max-w-[1480px] flex-wrap items-center justify-between gap-2 px-4 py-3 sm:px-6 lg:px-8">
            <div className="flex min-w-0 items-center gap-2 text-[11px]">
              <span className="hidden text-[10px] font-bold uppercase tracking-[0.14em] text-[#7c7c7c] sm:inline">Research dashboard</span>
              <span className="hidden text-[#4d4d4d] sm:inline">/</span>
              <span className="truncate font-bold text-white">
                <span className="mr-1.5 text-[10px] text-[#7c7c7c]">{current.num}</span>
                {current.label}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="hidden items-center gap-1.5 rounded-full border border-accent-red/25 bg-accent-red/10 px-2.5 py-1 text-[10px] font-semibold text-accent-red sm:inline-flex">
                <ShieldAlert className="h-3 w-3" aria-hidden />
                실제 칩 측정 아님
              </span>
              {data && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#181818] px-2.5 py-1 text-[10px] text-[#b3b3b3]">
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
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-accent-teal/10 text-accent-teal">
                <RefreshCw className="h-6 w-6 animate-spin" aria-hidden />
              </div>
              <h2 className="mt-4 text-base font-bold text-white">연구 데이터를 불러오는 중입니다</h2>
              <p className="mt-2 text-sm leading-6 text-[#b3b3b3]">
                Python이 생성한 모델 가중치와 실험 결과 JSON을 읽고 있습니다.
                <br />
                manifest · models · experiments · gauge_images · chip_lab
              </p>
            </Card>
          )}

          {status === 'error' && (
            <Card className="mx-auto mt-10 max-w-xl p-8 text-center sm:p-10">
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-accent-red/10 text-accent-red">
                <AlertTriangle className="h-6 w-6" aria-hidden />
              </div>
              <h2 className="mt-4 text-base font-bold text-white">연구 데이터를 불러오지 못했습니다</h2>
              <p className="mt-2 text-sm leading-6 text-[#b3b3b3]">
                {error ?? '네트워크 오류가 발생했습니다.'}
              </p>
              <p className="mt-2 text-xs leading-5 text-[#8f8f8f]">
                먼저 <span className="font-mono">python -m memristor_ai.cli export-web</span>으로 <span className="font-mono">web/public/data</span>를 생성한 뒤{' '}
                <span className="font-mono">npm run dev</span>로 개발 서버를 실행했는지 확인하세요. 파일을 직접 열면 브라우저가 JSON을 읽지 못합니다.
              </p>
              <button type="button" onClick={() => setRetryKey((k) => k + 1)} className="btn-teal mx-auto mt-5 !px-5 !py-2.5 text-xs">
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
              <div className="mt-8 flex flex-col-reverse gap-3 border-t border-white/[0.06] pt-5 sm:flex-row sm:items-center sm:justify-between">
                {prev ? (
                  <button
                    type="button"
                    onClick={() => navigate(prev.id)}
                    className="group flex items-center gap-3 rounded-full bg-[#181818] px-5 py-2.5 text-left transition hover:bg-[#252525]"
                  >
                    <ArrowLeft className="h-4 w-4 text-[#7c7c7c] transition group-hover:-translate-x-0.5 group-hover:text-accent-teal" aria-hidden />
                    <span>
                      <span className="block text-[10px] font-semibold uppercase tracking-[0.12em] text-[#7c7c7c]">이전 화면 · {prev.num}</span>
                      <span className="block text-[13px] font-semibold text-white">{prev.label}</span>
                    </span>
                  </button>
                ) : (
                  <span className="hidden sm:block" />
                )}
                {next ? (
                  <button
                    type="button"
                    onClick={() => navigate(next.id)}
                    className="group flex items-center gap-3 rounded-full bg-[#181818] px-5 py-2.5 text-right transition hover:bg-[#252525] sm:ml-auto"
                  >
                    <span>
                      <span className="block text-[10px] font-semibold uppercase tracking-[0.12em] text-[#7c7c7c]">다음 화면 · {next.num}</span>
                      <span className="block text-[13px] font-semibold text-white">{next.label}</span>
                    </span>
                    <ArrowRight className="h-4 w-4 text-[#7c7c7c] transition group-hover:translate-x-0.5 group-hover:text-accent-teal" aria-hidden />
                  </button>
                ) : (
                  <span className="hidden sm:block" />
                )}
              </div>
            </>
          )}
        </main>

        {/* Footer */}
        <footer className="border-t border-white/[0.06]">
          <div className="mx-auto flex w-full max-w-[1480px] flex-col gap-2 px-4 py-4 text-[10px] leading-5 text-[#7c7c7c] sm:px-6 lg:flex-row lg:items-center lg:justify-between lg:px-8">
            <p className="max-w-4xl">
              Memristor AI Gauge Lab · 고등학생 4인 연구팀 연구 시뮬레이터. 모든 결과는 MNIST 데이터와 가상 멤리스터 모델로 만든 시뮬레이션이며 실제
              반도체 칩 측정값이 아닙니다. 전도도 범위·64단계·편차 수준·학습 조건은 연구 계획서 기반의 잠정 설정값입니다.
            </p>
            {data && (
              <p className="shrink-0 text-[10px] text-[#6a6a6a]">
                v{data.manifest.version} · fingerprint {data.manifest.fingerprint}
              </p>
            )}
          </div>
        </footer>
      </div>
    </div>
  );
}
