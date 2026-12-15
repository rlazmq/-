import { useEffect, useRef, type ReactNode } from 'react';
import { Info, SlidersHorizontal } from 'lucide-react';
import { cn, MODE_COLORS, MODE_LABELS, smallLevel } from '../lib/format';
import type { Mode } from '../lib/types';

export type Tone = 'slate' | 'teal' | 'blue' | 'amber' | 'red' | 'violet' | 'green';

const BADGE_TONES: Record<Tone, string> = {
  slate: 'border-slate-200 bg-slate-100 text-slate-600',
  teal: 'border-teal-200 bg-teal-50 text-teal-800',
  blue: 'border-blue-200 bg-blue-50 text-blue-800',
  amber: 'border-amber-200 bg-amber-50 text-amber-800',
  red: 'border-rose-200 bg-rose-50 text-rose-800',
  violet: 'border-violet-200 bg-violet-50 text-violet-800',
  green: 'border-emerald-200 bg-emerald-50 text-emerald-800',
};

const NOTE_TONES: Record<Tone, string> = {
  slate: 'border-slate-200 bg-slate-50 text-slate-600',
  teal: 'border-teal-200/70 bg-teal-50/70 text-teal-900',
  blue: 'border-blue-200/70 bg-blue-50/70 text-blue-900',
  amber: 'border-amber-200/70 bg-amber-50/80 text-amber-950',
  red: 'border-rose-200/70 bg-rose-50/80 text-rose-950',
  violet: 'border-violet-200/70 bg-violet-50/80 text-violet-950',
  green: 'border-emerald-200/70 bg-emerald-50/70 text-emerald-950',
};

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <section className={cn('card', className)}>{children}</section>;
}

export function SectionTitle({
  eyebrow,
  title,
  description,
  right,
  className,
}: {
  eyebrow?: string;
  title: string;
  description?: string;
  right?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn('flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between', className)}>
      <div className="min-w-0">
        {eyebrow && <p className="eyebrow mb-1.5">{eyebrow}</p>}
        <h2 className="text-xl font-bold tracking-tight text-ink-900 sm:text-[22px]">{title}</h2>
        {description && <p className="mt-1.5 max-w-3xl text-sm leading-6 text-slate-500">{description}</p>}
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
        'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold leading-none',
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
    <div className={cn('flex gap-2.5 rounded-xl border px-4 py-3 text-[13px] leading-6', NOTE_TONES[tone], className)}>
      <Info className="mt-0.5 h-4 w-4 shrink-0 opacity-70" aria-hidden />
      <div className="min-w-0">
        {title && <p className="mb-0.5 font-semibold">{title}</p>}
        <div className="text-[13px] leading-6">{children}</div>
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
  icon,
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
    teal: 'text-accent-teal',
    blue: 'text-accent-blue',
    amber: 'text-accent-amber',
    red: 'text-accent-red',
    violet: 'text-accent-violet',
    green: 'text-emerald-700',
  };
  return (
    <div className={cn('card p-4 sm:p-5', className)}>
      <div className="flex items-center justify-between gap-2">
        <p className="text-[12px] font-semibold text-slate-500">{label}</p>
        {icon && <span className="text-slate-300">{icon}</span>}
      </div>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span className={cn('num text-[26px] font-semibold leading-none tracking-tight sm:text-[28px]', accent[tone])}>{value}</span>
        {unit && <span className="text-xs font-medium text-slate-400">{unit}</span>}
      </div>
      {hint && <div className="mt-2 text-[12px] leading-5 text-slate-500">{hint}</div>}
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
        'flex flex-col gap-3 rounded-2xl border border-slate-200/80 bg-white/80 p-3 shadow-sm sm:p-4 xl:flex-row xl:items-center xl:justify-between',
        className,
      )}
    >
      <div className="flex flex-wrap items-center gap-3">
        <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-400">
          <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden />
          실험 조건
        </span>
        <div role="tablist" aria-label="편차 종류" className="inline-flex rounded-xl bg-slate-100 p-1">
          {modeList.map((m) => (
            <button
              key={m}
              type="button"
              role="tab"
              aria-selected={mode === m}
              onClick={() => onModeChange(m)}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition',
                mode === m ? 'bg-white text-ink-900 shadow-sm' : 'text-slate-500 hover:text-slate-800',
              )}
            >
              <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: MODE_COLORS[m] }} />
              {MODE_LABELS[m]}
            </button>
          ))}
        </div>
      </div>
      {showLevel && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="eyebrow mr-1">상대 표준편차</span>
          {levels.map((l) => (
            <button
              key={l}
              type="button"
              onClick={() => onLevelChange(l)}
              aria-pressed={level === l}
              className={cn(
                'num min-w-[46px] rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition',
                level === l ? 'border-ink-900 bg-ink-900 text-white shadow-sm' : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50',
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
      className={cn('pixelated shrink-0 rounded-md border border-slate-800/20 bg-black', className)}
      style={{ width: size, height: size }}
    />
  );
}

export function KeyValue({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  return (
    <div className={cn('flex items-center justify-between gap-3 border-b border-slate-100 py-2 last:border-b-0', className)}>
      <span className="text-[12px] text-slate-500">{label}</span>
      <span className="text-right text-[12px] font-semibold text-slate-800">{children}</span>
    </div>
  );
}

export function ChartTooltip({ active, payload, label, formatter }: any) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-xl border border-slate-200 bg-white/95 px-3.5 py-2.5 text-xs shadow-lift backdrop-blur">
      {label !== undefined && <p className="mb-1.5 font-mono text-[11px] font-semibold text-slate-500">{label}</p>}
      <div className="space-y-1">
        {payload.map((entry: any, idx: number) => (
          <div key={idx} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-slate-600">
              <span className="h-2 w-2 rounded-sm" style={{ backgroundColor: entry.color || entry.fill || '#64748b' }} />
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
        <span key={item.label} className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
          <span className="h-2 w-2 rounded-full" style={{ backgroundColor: item.color }} />
          {item.label}
        </span>
      ))}
    </div>
  );
}
