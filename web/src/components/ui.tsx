import { useEffect, useRef, type ReactNode } from 'react';
import { cn, MODE_COLORS, MODE_LABELS, smallLevel } from '../lib/format';
import type { Mode } from '../lib/types';

export type Tone = 'slate' | 'teal' | 'blue' | 'amber' | 'red' | 'violet' | 'green';

/* 배지: 배경색 없이 얇은 테두리만 두른 작은 스탬프 */
const BADGE_TONES: Record<Tone, string> = {
  slate: 'border-[#b8ab99] text-[#5f564b]',
  teal: 'border-[#d5a595] text-[#93351f]',
  blue: 'border-[#a9bccd] text-[#345d84]',
  amber: 'border-[#d2b583] text-[#855217]',
  red: 'border-[#cfa59b] text-[#8f3228]',
  violet: 'border-[#bfb2c9] text-[#5d4a77]',
  green: 'border-[#b3c4ad] text-[#3d5637]',
};

/* 안내 메모: 상자 대신 왼쪽 규칙선만 두른 여백 주석 */
const NOTE_TONES: Record<Tone, string> = {
  slate: 'border-[#bfb4a3] text-[#4a433a]',
  teal: 'border-[#b8452c] text-[#6f3023]',
  blue: 'border-[#6f8ba8] text-[#2f4c66]',
  amber: 'border-[#c1843a] text-[#684b1e]',
  red: 'border-[#993b31] text-[#75332a]',
  violet: 'border-[#6f5d8a] text-[#514267]',
  green: 'border-[#4d7b58] text-[#3b5036]',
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
    <div className={cn('flex flex-col gap-4 border-b border-[#bfb4a3] pb-4 sm:flex-row sm:items-end sm:justify-between', className)}>
      <div className="min-w-0">
        <h2 className="font-display text-[27px] font-bold leading-[1.25] text-ink-900 sm:text-[32px]">{title}</h2>
        {description && <p className="mt-2 max-w-3xl text-[14.5px] leading-[1.8] text-slate-600">{description}</p>}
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
        'inline-flex items-center gap-1 whitespace-nowrap rounded-[2px] border bg-transparent px-1.5 py-[3px] text-[10.5px] font-medium leading-none tracking-normal',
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
        <div className="text-[13px] leading-[1.7] text-[#352f29]">{children}</div>
      </div>
    </div>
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
    teal: 'text-[#9c3924]',
    blue: 'text-[#345d84]',
    amber: 'text-[#8b571b]',
    red: 'text-[#8f3228]',
    violet: 'text-[#5d4a77]',
    green: 'text-[#3f5a39]',
  };
  return (
    <div className={cn('border-t border-[#bfb4a3] pt-3', className)}>
      <p className="text-[12px] font-medium leading-5 text-slate-600">{label}</p>
      <div className="mt-1.5 flex items-baseline gap-1.5">
        <span className={cn('num font-display text-[28px] font-bold leading-none sm:text-[31px]', accent[tone])}>{value}</span>
        {unit && <span className="text-[12px] font-medium text-slate-500">{unit}</span>}
      </div>
      {hint && <div className="mt-2 text-[12px] leading-[1.65] text-slate-500">{hint}</div>}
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
    <div
      className={cn(
        'flex flex-col gap-3 border-y border-[#bfb4a3] py-3 xl:flex-row xl:items-center xl:justify-between xl:gap-6',
        className,
      )}
    >
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <span className="text-[12px] font-medium text-slate-500">편차 종류</span>
        <div role="tablist" aria-label="편차 종류" className="flex flex-wrap items-center gap-x-1 gap-y-1">
          {modeList.map((m) => (
            <button
              key={m}
              type="button"
              role="tab"
              aria-selected={mode === m}
              onClick={() => onModeChange(m)}
              className={cn(
                'relative inline-flex items-center gap-1.5 px-2.5 pb-1.5 pt-1 text-[13px] transition-colors',
                mode === m
                  ? 'font-semibold text-ink-900 after:absolute after:inset-x-2 after:bottom-0 after:h-[2px] after:bg-accent-teal'
                  : 'font-normal text-slate-500 hover:text-ink-900',
              )}
            >
              <span className="h-2 w-2 rounded-[1px]" style={{ backgroundColor: MODE_COLORS[m] }} aria-hidden />
              {MODE_LABELS[m]}
            </button>
          ))}
        </div>
      </div>
      {showLevel && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1.5 text-[12px] font-medium text-slate-500">상대 표준편차</span>
          {levels.map((l) => (
            <button
              key={l}
              type="button"
              onClick={() => onLevelChange(l)}
              aria-pressed={level === l}
              className={cn(
                'num min-w-[44px] rounded-[3px] border px-2.5 py-1 text-[12px] font-semibold transition-colors',
                level === l
                  ? 'border-accent-teal bg-accent-teal text-[#fbf8f1]'
                  : 'border-[#c9beae] bg-transparent text-slate-600 hover:border-[#8a7e6f] hover:bg-[#ebe4d8] hover:text-ink-900',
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
      className={cn('pixelated shrink-0 rounded-[2px] border border-[#c9beae] bg-black', className)}
      style={{ width: size, height: size }}
    />
  );
}

export function KeyValue({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  return (
    <div className={cn('flex items-center justify-between gap-3 border-b border-[#ddd4c6] py-1.5 last:border-b-0', className)}>
      <span className="text-[12px] text-slate-500">{label}</span>
      <span className="text-right text-[12px] font-semibold text-ink-900">{children}</span>
    </div>
  );
}

export function ChartTooltip({ active, payload, label, formatter }: any) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-[2px] border border-[#c9beae] bg-[#fbf8f1] px-3 py-2 text-xs shadow-lift">
      {label !== undefined && <p className="mb-1.5 border-b border-[#e0d8cb] pb-1 text-[11px] font-semibold text-slate-600">{label}</p>}
      <div className="space-y-0.5">
        {payload.map((entry: any, idx: number) => (
          <div key={idx} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-slate-600">
              <span
                className="h-2 w-2 rounded-[1px]"
                style={{ backgroundColor: entry.color || entry.fill || '#9d9181' }}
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
          <span className="h-2 w-2 rounded-[1px]" style={{ backgroundColor: item.color }} />
          {item.label}
        </span>
      ))}
    </div>
  );
}
