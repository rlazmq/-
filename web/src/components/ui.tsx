import { useEffect, useRef, type ReactNode } from 'react';
import { cn, MODE_COLORS, MODE_LABELS, smallLevel } from '../lib/format';
import type { Mode } from '../lib/types';

export type Tone = 'slate' | 'teal' | 'blue' | 'amber' | 'red' | 'violet' | 'green';

/* 배지: 옅은 배경에 둥근 사각형 — 상태를 조용히 구분한다 */
const BADGE_TONES: Record<Tone, string> = {
  slate: 'bg-[#f0f1f4] text-[#525a68]',
  teal: 'bg-[#eaf0fe] text-[#1b44bd]',
  blue: 'bg-[#e6f4f6] text-[#0d6675]',
  amber: 'bg-[#fdf3e3] text-[#8a5410]',
  red: 'bg-[#fceceb] text-[#a8322d]',
  violet: 'bg-[#efedfb] text-[#5646b5]',
  green: 'bg-[#eaf5ef] text-[#24664c]',
};

/* 안내 메모: 상자 대신 왼쪽 규칙선만 두른 주석 */
const NOTE_TONES: Record<Tone, string> = {
  slate: 'border-[#c9ced6] text-[#3c414b]',
  teal: 'border-[#2553d9] text-[#1b3fa8]',
  blue: 'border-[#0f7a8a] text-[#25566b]',
  amber: 'border-[#c27c1e] text-[#7a4c14]',
  red: 'border-[#c2403a] text-[#8f302c]',
  violet: 'border-[#6857c9] text-[#4c418f]',
  green: 'border-[#2f7d5c] text-[#2a5d45]',
};

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <section className={cn('card', className)}>{children}</section>;
}

export function SectionTitle({
  title,
  description,
  right,
  className,
}: {
  title: string;
  description?: string;
  right?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn('flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between', className)}>
      <div className="min-w-0">
        <h2 className="break-keep font-display text-[26px] font-bold leading-[1.25] tracking-[-0.03em] text-ink-900 sm:text-[32px] lg:text-[34px]">{title}</h2>
        {description && <p className="mt-2.5 max-w-3xl text-[14.5px] leading-[1.75] text-slate-600">{description}</p>}
      </div>
      {right && <div className="shrink-0">{right}</div>}
    </div>
  );
}

export function Badge({
  children,
  tone = 'slate',
  className,
}: {
  children: ReactNode;
  tone?: Tone;
  className?: string;
}) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 whitespace-nowrap rounded-md px-2 py-[3px] text-[11px] font-medium leading-[1.35] tracking-normal',
        BADGE_TONES[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

export function InfoNote({
  children,
  tone = 'slate',
  title,
  className,
}: {
  children: ReactNode;
  tone?: Tone;
  title?: string;
  className?: string;
}) {
  return (
    <div className={cn('border-l-2 py-0.5 pl-3.5 text-[13px] leading-[1.7]', NOTE_TONES[tone], className)}>
      <div className="min-w-0">
        {title && <p className="mb-0.5 font-semibold">{title}</p>}
        <div className="text-[13px] leading-[1.7] text-[#3c414b]">{children}</div>
      </div>
    </div>
  );
}

/* 보조 설명은 기본 화면에서 접어 두고 필요할 때만 펼친다 */
export function Fold({
  label = '자세히 보기',
  openLabel = '접기',
  children,
  className,
}: {
  label?: string;
  openLabel?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <details className={cn('group mt-5 border-t border-[#eceef2] pt-3.5', className)}>
      <summary className="flex w-fit cursor-pointer list-none items-center gap-1.5 rounded-md text-[12px] font-medium text-slate-500 transition-colors hover:text-ink-900 [&::-webkit-details-marker]:hidden">
        <svg viewBox="0 0 16 16" className="h-3.5 w-3.5 text-slate-400 transition-transform group-open:rotate-90" aria-hidden>
          <path d="M6 3.5 10.5 8 6 12.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        <span className="group-open:hidden">{label}</span>
        <span className="hidden group-open:inline">{openLabel}</span>
      </summary>
      <div className="mt-3 text-[13px] leading-[1.75] text-slate-600">{children}</div>
    </details>
  );
}

export function StatCard({
  label,
  value,
  unit,
  hint,
  tone = 'slate',
  className,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  hint?: ReactNode;
  tone?: Tone;
  icon?: ReactNode;
  className?: string;
}) {
  const accent: Record<Tone, string> = {
    slate: 'text-ink-900',
    teal: 'text-ink-900',
    blue: 'text-ink-900',
    green: 'text-ink-900',
    amber: 'text-[#9a5c12]',
    red: 'text-[#b33a34]',
    violet: 'text-[#5646b5]',
  };
  return (
    <div className={cn('card p-4', className)}>
      <p className="text-[12px] font-medium leading-5 text-slate-500">{label}</p>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span className={cn('num font-display text-[26px] font-bold leading-none sm:text-[28px]', accent[tone])}>{value}</span>
        {unit && <span className="text-[12px] font-medium text-slate-500">{unit}</span>}
      </div>
      {hint && <div className="mt-2 text-[11.5px] leading-[1.6] text-slate-500">{hint}</div>}
    </div>
  );
}

export function ModeLevelSelector({
  mode,
  level,
  modes,
  levels,
  onModeChange,
  onLevelChange,
  showLevel = true,
  className,
}: {
  mode: Mode;
  level: number;
  modes?: Mode[];
  levels: number[];
  onModeChange: (mode: Mode) => void;
  onLevelChange: (level: number) => void;
  showLevel?: boolean;
  className?: string;
}) {
  const modeList = modes ?? ['read', 'device', 'both'];
  return (
    <div className={cn('flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between sm:gap-6', className)}>
      <div className="flex flex-wrap items-center gap-3">
        <div role="tablist" aria-label="편차 종류" className="inline-flex items-center gap-0.5 rounded-[10px] bg-[#eceef2] p-1">
          {modeList.map((m) => (
            <button
              key={m}
              type="button"
              role="tab"
              aria-selected={mode === m}
              onClick={() => onModeChange(m)}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-[7px] px-3 py-1.5 text-[12.5px] transition-colors',
                mode === m
                  ? 'bg-white font-semibold text-ink-900 shadow-sm'
                  : 'font-medium text-slate-500 hover:text-ink-900',
              )}
            >
              <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: MODE_COLORS[m] }} aria-hidden />
              {MODE_LABELS[m]}
            </button>
          ))}
        </div>
      </div>
      {showLevel && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[12px] font-medium text-slate-500">상대 표준편차</span>
          {levels.map((l) => (
            <button
              key={l}
              type="button"
              onClick={() => onLevelChange(l)}
              aria-pressed={level === l}
              className={cn(
                'num min-w-[42px] rounded-lg border px-2.5 py-1.5 text-[12px] font-medium transition-colors',
                level === l
                  ? 'border-[#2553d9] bg-[#2553d9] text-white'
                  : 'border-[#dfe2e8] bg-white text-slate-600 hover:border-[#c2c8d2] hover:text-ink-900',
              )}
            >
              {smallLevel(l)}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/** Renders 784 MNIST-style uint8 or 0..255 float pixels as a crisp 28x28 canvas. */
export function PixelImage({
  pixels,
  size = 56,
  className,
  label,
}: {
  pixels: number[] | ArrayLike<number>;
  size?: number;
  className?: string;
  label?: string;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const raw = pixels[i] ?? 0;
      const v = Math.max(0, Math.min(255, Math.round(raw <= 1 ? raw * 255 : raw)));
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [pixels]);
  return (
    <canvas
      ref={ref}
      width={28}
      height={28}
      role="img"
      aria-label={label ?? 'MNIST 손글씨 이미지'}
      className={cn('pixelated shrink-0 rounded-md border border-[#e0e3e8] bg-black', className)}
      style={{ width: size, height: size }}
    />
  );
}

export function KeyValue({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  return (
    <div className={cn('flex items-center justify-between gap-3 border-b border-[#eceef2] py-1.5 last:border-b-0', className)}>
      <span className="text-[12px] text-slate-500">{label}</span>
      <span className="text-right text-[12px] font-semibold text-ink-900">{children}</span>
    </div>
  );
}

export function ChartTooltip({ active, payload, label, formatter }: any) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-lg border border-[#e3e5ea] bg-white px-3 py-2 text-xs shadow-lift">
      {label !== undefined && <p className="mb-1.5 border-b border-[#eceef2] pb-1 text-[11px] font-semibold text-slate-500">{label}</p>}
      <div className="space-y-0.5">
        {payload.map((entry: any, idx: number) => (
          <div key={idx} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-slate-600">
              <span
                className="h-2 w-2 rounded-[2px]"
                style={{ backgroundColor: entry.color || entry.fill || '#9aa1ad' }}
              />
              {entry.name}
            </span>
            <span className="num font-semibold text-ink-900">
              {formatter ? formatter(entry.value, entry.name) : entry.value}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function LegendDots({ items }: { items: Array<{ label: string; color: string }> }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
      {items.map((item) => (
        <span key={item.label} className="inline-flex items-center gap-1.5 text-[11.5px] font-medium text-slate-600">
          <span className="h-2 w-2 rounded-[2px]" style={{ backgroundColor: item.color }} />
          {item.label}
        </span>
      ))}
    </div>
  );
}
