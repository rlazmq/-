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

/** 멤리스터의 히스테리시스 루프를 닮은 손그림풍 로고 마크 */
function BrandMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn('shrink-0', className)} aria-hidden>
      <rect x="0.75" y="0.75" width="30.5" height="30.5" fill="none" stroke="#231f1b" strokeWidth="1.5" />
      <path
        d="M5.5 23.5 H10 C14.2 23.5 12.6 8.5 16.8 8.5 C21 8.5 19.4 23.5 23.6 23.5 H26.5"
        fill="none"
        stroke="#231f1b"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <circle cx="21.4" cy="15.8" r="2.1" fill="#b8452c" />
      <path d="M5.5 5.5 H9 M23 5.5 H26.5" stroke="#231f1b" strokeWidth="1.5" />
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
      {/* 마스트헤드 */}
      <header className="border-b border-[#231f1b]">
        <div className="mx-auto w-full max-w-[1240px] px-4 pb-4 pt-5 sm:px-6 lg:px-8 lg:pt-7">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <BrandMark className="h-8 w-8" />
              <p className="text-[12px] font-medium leading-5 text-slate-600">
                연구 노트 <span className="mx-1 text-slate-400">·</span> 고등학생 4인 연구팀
              </p>
            </div>
            <p className="hidden rounded-[2px] border border-[#b07a6c] px-2 py-0.5 text-[11px] font-medium leading-[1.5] text-[#93351f] sm:block">
              가상 모델 시뮬레이션 · 실제 칩 측정 아님
            </p>
          </div>

          <div className="mt-4 flex flex-col gap-3 lg:mt-5 lg:flex-row lg:items-end lg:justify-between lg:gap-8">
            <div className="min-w-0">
              <h1 className="break-keep font-display text-[28px] font-bold leading-[1.25] tracking-[-0.01em] text-ink-900 sm:text-[38px] lg:text-[42px]">
                멤리스터 AI 반도체 판정 안정성 연구
              </h1>
              <p className="mt-2 max-w-2xl text-[13.5px] leading-[1.8] text-slate-600 sm:text-[14px]">
                손글씨 숫자를 읽는 동안 흔들리는 판정을, 가상 멤리스터 모델로 하나씩 재어 보는 시뮬레이터입니다.
              </p>
            </div>
            <p className="w-fit rounded-[2px] border border-[#b07a6c] px-2 py-0.5 text-[11px] font-medium leading-[1.5] text-[#93351f] sm:hidden">
              가상 모델 시뮬레이션 · 실제 칩 측정 아님
            </p>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-x-6 gap-y-1 border-t border-[#d5cbbb] pt-2.5 text-[11.5px] leading-[1.6] text-slate-500">
            <p>전도도 1.4–3.5 mS · 64단계 · 편차 0/1/2/5/10/20% · MNIST 50k / 10k / 10k</p>
            {data && (
              <p>
                Python JSON <span className="mx-1 text-slate-400">·</span> {generatedLabel}{' '}
                <span className="mx-1 text-slate-400">·</span> v{data.manifest.version} / {data.manifest.fingerprint}
              </p>
            )}
          </div>
        </div>
      </header>

      {/* 챕터 내비게이션 */}
      <nav
        aria-label="연구 챕터"
        className="sticky top-0 z-30 border-b border-[#bfb4a3] bg-[#f4f0e7]/95 backdrop-blur-sm"
      >
        <div ref={navRef} className="nav-scroll mx-auto flex w-full max-w-[1240px] gap-0.5 overflow-x-auto px-4 sm:px-6 lg:px-8">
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
                  'inline-flex shrink-0 items-baseline gap-1.5 whitespace-nowrap border-b-2 px-2.5 pb-2 pt-2.5 text-[13px] transition-colors sm:px-3.5',
                  active
                    ? 'border-accent-teal font-semibold text-ink-900'
                    : 'border-transparent font-normal text-slate-500 hover:border-[#c9beae] hover:text-ink-900',
                )}
              >
                <span
                  className={cn(
                    'num text-[11px] font-medium',
                    active ? 'text-[#9c3924]' : 'text-slate-400',
                  )}
                >
                  {s.num}
                </span>
                {s.shortLabel}
              </button>
            );
          })}
          <span className="ml-auto hidden shrink-0 items-center pl-4 text-[11.5px] text-slate-500 xl:flex">
            {currentIndex + 1} / {SCREENS.length}장
          </span>
        </div>
      </nav>

      {/* 본문 */}
      <main className="mx-auto w-full max-w-[1240px] flex-1 px-4 pb-12 pt-7 sm:px-6 lg:px-8 lg:pt-9">
        {status === 'loading' && (
          <div className="mx-auto max-w-xl border-y border-[#bfb4a3] py-10 text-center">
            <h2 className="font-display text-[22px] font-bold text-ink-900">연구 데이터를 불러오는 중입니다</h2>
            <p className="mt-2 text-[13.5px] leading-[1.8] text-slate-600">
              Python이 생성한 모델 가중치와 실험 결과 JSON을 읽고 있습니다.
              <br />
              manifest · models · experiments · gauge_images · chip_lab
            </p>
          </div>
        )}

        {status === 'error' && (
          <div className="mx-auto max-w-xl border-y border-[#bfb4a3] py-8 text-center">
            <h2 className="font-display text-[22px] font-bold text-ink-900">연구 데이터를 불러오지 못했습니다</h2>
            <p className="mt-2 text-[13.5px] leading-[1.8] text-slate-600">
              {error ?? '네트워크 오류가 발생했습니다.'}
            </p>
            <p className="mt-2 text-[12px] leading-[1.8] text-slate-500">
              먼저 <code className="rounded-[2px] bg-[#ebe4d8] px-1 py-0.5 text-[11.5px]">python -m memristor_ai.cli export-web</code>으로{' '}
              <code className="rounded-[2px] bg-[#ebe4d8] px-1 py-0.5 text-[11.5px]">web/public/data</code>를 생성한 뒤{' '}
              <code className="rounded-[2px] bg-[#ebe4d8] px-1 py-0.5 text-[11.5px]">npm run dev</code>로 개발 서버를 실행했는지
              확인하세요. 파일을 직접 열면 브라우저가 JSON을 읽지 못합니다.
            </p>
            <button type="button" onClick={() => setRetryKey((k) => k + 1)} className="btn btn-primary mt-5">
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
            <div className="mt-10 flex flex-col gap-4 border-t border-[#bfb4a3] pt-4 sm:flex-row sm:items-start sm:justify-between">
              {prev ? (
                <button
                  type="button"
                  onClick={() => navigate(prev.id)}
                  className="group flex items-start gap-2.5 text-left text-slate-600"
                >
                  <span aria-hidden className="mt-[1px] text-[15px] leading-6 text-slate-400 transition group-hover:-translate-x-0.5 group-hover:text-[#9c3924]">
                    ←
                  </span>
                  <span>
                    <span className="block text-[11.5px] leading-5 text-slate-500">이전 · {prev.num}</span>
                    <span className="block text-[14px] font-medium leading-6 text-ink-900 group-hover:text-[#9c3924]">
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
                  className="group flex items-start gap-2.5 text-left text-slate-600 sm:ml-auto sm:text-right"
                >
                  <span>
                    <span className="block text-[11.5px] leading-5 text-slate-500">다음 · {next.num}</span>
                    <span className="block text-[14px] font-medium leading-6 text-ink-900 group-hover:text-[#9c3924]">
                      {next.label}
                    </span>
                  </span>
                  <span aria-hidden className="mt-[1px] text-[15px] leading-6 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-[#9c3924]">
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
      <footer className="border-t border-[#231f1b]">
        <div className="mx-auto flex w-full max-w-[1240px] flex-col gap-3 px-4 py-5 text-[11.5px] leading-[1.8] text-slate-500 sm:px-6 lg:flex-row lg:items-start lg:justify-between lg:gap-8 lg:px-8">
          <div className="max-w-3xl">
            <p className="font-medium text-slate-700">멤리스터 AI 판정 안정성 연구 · 고등학생 4인 연구팀</p>
            <p className="mt-1">
              모든 결과는 MNIST 데이터와 가상 멤리스터 모델로 만든 시뮬레이션이며 실제 반도체 칩 측정값이 아닙니다. 전도도 범위·64단계·편차
              수준·학습 조건은 연구 계획서 기반의 잠정 설정값입니다. 공식 MNIST test 10,000장은 학습·조기 종료·임계값 조정·난이도 선정에
              사용하지 않았습니다.
            </p>
          </div>
          {data && (
            <p className="shrink-0 text-[11px] leading-[1.8] text-slate-500 lg:text-right">
              v{data.manifest.version}
              <br />
              fingerprint {data.manifest.fingerprint}
              <br />
              generated {generatedLabel}
            </p>
          )}
        </div>
      </footer>
    </div>
  );
}
