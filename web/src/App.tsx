import { useEffect, useMemo, useRef, useState } from 'react';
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
}

const SCREENS: ScreenDef[] = [
  { id: 'principle', num: '01', label: '멤리스터 계산 원리', shortLabel: '계산 원리' },
  { id: 'draw', num: '02', label: '직접 AI 판정', shortLabel: '직접 판정' },
  { id: 'compare', num: '03', label: '칩 비교', shortLabel: '칩 비교' },
  { id: 'health', num: '04', label: 'AI 칩 건강검진', shortLabel: '건강검진' },
  { id: 'results', num: '05', label: '연구 결과', shortLabel: '연구 결과' },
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

/** 멤리스터의 히스테리시스 루프를 닮은 로고 마크 */
function BrandMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 28 28" className={cn('shrink-0', className)} aria-hidden>
      <path
        d="M3 21.5c4.6 0 4-14 11-14s6.4 14 11 14"
        fill="none"
        stroke="#16181d"
        strokeWidth="2.3"
        strokeLinecap="round"
      />
      <path
        d="M3 21.5c6.8 0 6.4-9.2 11-9.2"
        fill="none"
        stroke="#2553d9"
        strokeWidth="2.3"
        strokeLinecap="round"
      />
      <circle cx="22" cy="7.5" r="2.2" fill="#2553d9" />
    </svg>
  );
}

export default function App() {
  const [screen, setScreen] = useState<ScreenKey>(() => readScreenFromHash());
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<LoadedData | null>(null);
  const [retryKey, setRetryKey] = useState(0);
  const navRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onHash = () => setScreen(readScreenFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  // 좁은 화면에서 활성 챕터 탭이 항상 보이도록 가로 스크롤 위치를 맞춘다.
  useEffect(() => {
    const nav = navRef.current;
    const tab = nav?.querySelector<HTMLElement>(`[data-screen="${screen}"]`);
    if (!nav || !tab || nav.scrollWidth <= nav.clientWidth) return;
    const navRect = nav.getBoundingClientRect();
    const tabRect = tab.getBoundingClientRect();
    const target = nav.scrollLeft + (tabRect.left - navRect.left) - (nav.clientWidth - tabRect.width) / 2;
    nav.scrollTo({ left: Math.max(0, target), behavior: 'smooth' });
  }, [screen]);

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

  const currentIndex = SCREENS.findIndex((s) => s.id === screen);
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
    <div className="min-h-screen bg-lab-bg text-ink-900">
      {/* 상단 헤더 + 챕터 내비게이션 */}
      <header className="sticky top-0 z-40 border-b border-[#e4e7ec] bg-white/95 backdrop-blur">
        <div className="mx-auto flex w-full max-w-[1240px] flex-wrap items-center px-4 sm:px-6 lg:h-[60px] lg:flex-nowrap lg:gap-6 lg:px-8">
          <div className="flex h-[56px] w-full items-center justify-between gap-3 lg:h-full lg:w-auto lg:justify-start">
            <a
              href="#/principle"
              onClick={(e) => {
                if (screen === 'principle') {
                  e.preventDefault();
                  window.scrollTo({ top: 0, behavior: 'smooth' });
                }
              }}
              className="flex items-center gap-2.5"
            >
              <BrandMark className="h-6 w-6" />
              <span>
                <h1 className="text-[14px] font-semibold leading-tight tracking-[-0.02em] text-ink-900">멤리스터 판정 연구</h1>
                <span className="block text-[10.5px] font-medium leading-tight text-slate-500">고등학생 4인 연구팀 · 시뮬레이터</span>
              </span>
            </a>
            <span className="flex shrink-0 items-center gap-1.5 text-[11px] font-medium text-slate-500 lg:hidden">
              <span className="h-1.5 w-1.5 rounded-full bg-accent-teal" aria-hidden />
              가상 모델 시뮬레이션
            </span>
          </div>

          <nav
            ref={navRef}
            aria-label="연구 챕터"
            className="nav-scroll order-3 -mx-4 flex h-10 w-[calc(100%+2rem)] items-stretch gap-0.5 self-stretch overflow-x-auto border-t border-[#eef0f3] px-3 sm:-mx-6 sm:w-[calc(100%+3rem)] sm:px-5 lg:order-none lg:mx-0 lg:ml-auto lg:h-full lg:w-auto lg:border-t-0 lg:px-0"
          >
            {SCREENS.map((s) => {
              const active = s.id === screen;
              return (
                <button
                  key={s.id}
                  type="button"
                  data-screen={s.id}
                  onClick={() => navigate(s.id)}
                  aria-current={active ? 'page' : undefined}
                  aria-label={`${s.num} ${s.label}`}
                  className={cn(
                    'relative inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-2.5 text-[13px] transition-colors sm:px-3',
                    active
                      ? 'font-semibold text-ink-900 after:absolute after:inset-x-2.5 after:bottom-0 after:h-[2px] after:bg-accent-teal sm:after:inset-x-3'
                      : 'font-medium text-slate-500 hover:text-ink-900',
                  )}
                >
                  <span className={cn('num text-[11px] font-medium', active ? 'text-accent-teal' : 'text-slate-400')}>{s.num}</span>
                  {s.shortLabel}
                </button>
              );
            })}
          </nav>

          <span className="hidden shrink-0 items-center gap-1.5 text-[11px] font-medium text-slate-500 lg:flex">
            <span className="h-1.5 w-1.5 rounded-full bg-accent-teal" aria-hidden />
            가상 모델 시뮬레이션
            <span className="hidden text-slate-400 xl:inline">· 실제 칩 측정 아님</span>
          </span>
        </div>
      </header>

      {/* 본문 */}
      <main className="mx-auto w-full max-w-[1240px] flex-1 px-4 pb-16 pt-7 sm:px-6 lg:px-8 lg:pt-10">
        {status === 'loading' && (
          <div className="mx-auto max-w-xl py-16 text-center">
            <h2 className="font-display text-[22px] font-bold tracking-[-0.02em] text-ink-900">연구 데이터를 불러오는 중입니다</h2>
            <p className="mt-2 text-[13.5px] leading-[1.8] text-slate-600">
              Python이 생성한 모델 가중치와 실험 결과 JSON을 읽고 있습니다.
              <br />
              manifest · models · experiments · gauge_images · chip_lab
            </p>
          </div>
        )}

        {status === 'error' && (
          <div className="mx-auto max-w-xl rounded-[12px] border border-[#e4e7ec] bg-white px-6 py-8 text-center">
            <h2 className="font-display text-[22px] font-bold tracking-[-0.02em] text-ink-900">연구 데이터를 불러오지 못했습니다</h2>
            <p className="mt-2 text-[13.5px] leading-[1.8] text-slate-600">
              {error ?? '네트워크 오류가 발생했습니다.'}
            </p>
            <p className="mt-2 text-[12px] leading-[1.8] text-slate-500">
              먼저 <code className="rounded bg-[#f0f1f4] px-1 py-0.5 text-[11.5px]">python -m memristor_ai.cli export-web</code>으로{' '}
              <code className="rounded bg-[#f0f1f4] px-1 py-0.5 text-[11.5px]">web/public/data</code>를 생성한 뒤{' '}
              <code className="rounded bg-[#f0f1f4] px-1 py-0.5 text-[11.5px]">npm run dev</code>로 개발 서버를 실행했는지
              확인하세요. 파일을 직접 열면 브라우저가 JSON을 읽지 못합니다.
            </p>
            <button type="button" onClick={() => setRetryKey((k) => k + 1)} className="btn-primary mt-5">
              다시 불러오기
            </button>
          </div>
        )}

        {status === 'ready' && data && (
          <>
            <div key={screen}>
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

            {/* 이전/다음 장 */}
            <div className="mt-10 flex flex-col gap-4 border-t border-[#e4e7ec] pt-6 sm:flex-row sm:items-start sm:justify-between">
              {prev ? (
                <button
                  type="button"
                  onClick={() => navigate(prev.id)}
                  className="group flex items-start gap-2.5 text-left"
                >
                  <span aria-hidden className="mt-[1px] text-[15px] leading-6 text-slate-400 transition group-hover:-translate-x-0.5 group-hover:text-accent-teal">
                    ←
                  </span>
                  <span>
                    <span className="block text-[11.5px] leading-5 text-slate-500">이전 · {prev.num}</span>
                    <span className="block text-[14px] font-medium leading-6 text-ink-900 group-hover:text-accent-teal">
                      {prev.label}
                    </span>
                  </span>
                </button>
              ) : (
                <span className="hidden sm:block" />
              )}
              {next ? (
                <button
                  type="button"
                  onClick={() => navigate(next.id)}
                  className="group flex items-start gap-2.5 text-left sm:ml-auto sm:text-right"
                >
                  <span>
                    <span className="block text-[11.5px] leading-5 text-slate-500">다음 · {next.num}</span>
                    <span className="block text-[14px] font-medium leading-6 text-ink-900 group-hover:text-accent-teal">
                      {next.label}
                    </span>
                  </span>
                  <span aria-hidden className="mt-[1px] text-[15px] leading-6 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-accent-teal">
                    →
                  </span>
                </button>
              ) : (
                <span className="hidden sm:block" />
              )}
            </div>
          </>
        )}
      </main>

      {/* 푸터 */}
      <footer className="border-t border-[#e4e7ec] bg-white">
        <div className="mx-auto flex w-full max-w-[1240px] flex-col gap-4 px-4 py-6 text-[11.5px] leading-[1.8] text-slate-500 sm:px-6 lg:flex-row lg:items-start lg:justify-between lg:gap-10 lg:px-8">
          <div className="max-w-3xl">
            <p className="font-semibold text-ink-900">멤리스터 AI 반도체 판정 안정성 연구 · 고등학생 4인 연구팀</p>
            <p className="mt-1.5">
              모든 결과는 MNIST 데이터와 가상 멤리스터 모델로 만든 시뮬레이션이며 실제 반도체 칩 측정값이 아닙니다. 전도도 범위(1.4–3.5 mS, 64단계)와
              편차 수준(0/1/2/5/10/20%), 학습 조건은 연구 계획서 기반의 잠정 설정값입니다. 공식 MNIST test 10,000장은 학습·조기 종료·임계값 조정·난이도
              선정에 사용하지 않았습니다.
            </p>
          </div>
          {data && (
            <p className="shrink-0 text-[11px] leading-[1.8] text-slate-500 lg:text-right">
              <span className="text-slate-600">Python JSON</span> · {generatedLabel}
              <br />
              v{data.manifest.version} · fingerprint {data.manifest.fingerprint}
            </p>
          )}
        </div>
      </footer>
    </div>
  );
}
