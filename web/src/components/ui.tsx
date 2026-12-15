import { useEffect, useRef, type ReactNode } from 'react';
import { Info, SlidersHorizontal } from 'lucide-react';
import { cn, MODE_COLORS, MODE_LABELS, smallLevel } from '../lib/format';
import type { Mode } from '../lib/types';

export type Tone = 'slate' | 'teal' | 'blue' | 'amber' | 'red' | 'violet' | 'green';

const BADGE_TONES: Record<Tone, string> = {
  slate: 'border-white/[0.08] bg-white/[0.06] text-[#b3b3b3]',
  teal: 'border-accent-teal/25 bg-accent-teal/10 text-accent-teal',
  blue: 'border-accent-blue/25 bg-accent-blue/10 text-accent-blue',
  amber: 'border-accent-amber/25 bg-accent-amber/10 text-accent-amber',
  red: 'border-accent-red/25 bg-accent-red/10 text-accent-red',
  violet: 'border-white/10 bg-white/[0.06] text-[#cbcbcb]',
  green: 'border-accent-teal/25 bg-accent-teal/10 text-accent-teal',
};

const NOTE_TONES: Record<Tone, string> = {
  slate: 'border-white/[0.06] bg-[#1f1f1f] text-[#cbcbcb]',
  teal: 'border-accent-teal/20 bg-accent-teal/[0.07] text-[#d6fbe2]',
  blue: 'border-accent-blue/20 bg-accent-blue/[0.08] text-[#cfe4ff]',
  amber: 'border-accent-amber/20 bg-accent-amber/[0.08] text-[#ffe0b0]',
  red: 'border-accent-red/20 bg-accent-red/[0.08] text-[#ffd9dd]',
  violet: 'border-white/10 bg-[#1f1f1f] text-[#e6e6e6]',
  green: 'border-accent-teal/20 bg-accent-teal/[0.07] text-[#d6fbe2]',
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
        <h2 className="text-[24px] font-bold leading-tight tracking-[-0.02em] text-white">{title}</h2>
        {description && <p className="mt-1.5 max-w-3xl text-sm leading-6 text-[#b3b3b3]">{description}</p>}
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
        'inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-1 text-[10.5px] font-semibold leading-none tracking-[0.02em]',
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
    slate: 'text-white',
    teal: 'text-accent-teal',
    blue: 'text-accent-blue',
    amber: 'text-accent-amber',
    red: 'text-accent-red',
    violet: 'text-[#cbcbcb]',
    green: 'text-accent-teal',
  };
  return (
    <div className={cn('card p-4 sm:p-5', className)}>
      <div className="flex items-center justify-between gap-2">
        <p className="text-[12px] font-semibold text-[#b3b3b3]">{label}</p>
        {icon && <span className="text-[#7c7c7c]">{icon}</span>}
      </div>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span className={cn('num text-[26px] font-bold leading-none tracking-[-0.02em] sm:text-[28px]', accent[tone])}>{value}</span>
        {unit && <span className="text-xs font-medium text-[#7c7c7c]">{unit}</span>}
      </div>
      {hint && <div className="mt-2 text-[12px] leading-5 text-[#949494]">{hint}</div>}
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
        'flex flex-col gap-3 rounded-lg border border-white/[0.04] bg-[#181818] p-3 shadow-card sm:p-4 xl:flex-row xl:items-center xl:justify-between',
        className,
      )}
    >
      <div className="flex flex-wrap items-center gap-3">
        <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#8f8f8f]">
          <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden />
          실험 조건
        </span>
        <div role="tablist" aria-label="편차 종류" className="inline-flex rounded-full bg-[#121212] p-1">
          {modeList.map((m) => (
            <button
              key={m}
              type="button"
              role="tab"
              aria-selected={mode === m}
              onClick={() => onModeChange(m)}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-bold transition',
                mode === m ? 'bg-[#2a2a2a] text-white shadow-sm' : 'text-[#b3b3b3] hover:text-white',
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
                'num min-w-[46px] rounded-full border px-3 py-1.5 text-xs font-bold transition',
                level === l
                  ? 'border-transparent bg-accent-teal text-black shadow-sm'
                  : 'border-white/[0.08] bg-[#1f1f1f] text-[#b3b3b3] hover:bg-[#2a2a2a] hover:text-white',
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
      className={cn('pixelated shrink-0 rounded-md border border-white/10 bg-black', className)}
      style={{ width: size, height: size }}
    />
  );
}

export function KeyValue({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  return (
    <div className={cn('flex items-center justify-between gap-3 border-b border-white/[0.06] py-2 last:border-b-0', className)}>
      <span className="text-[12px] text-[#949494]">{label}</span>
      <span className="text-right text-[12px] font-semibold text-white">{children}</span>
    </div>
  );
}

export function ChartTooltip({ active, payload, label, formatter }: any) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-lg border border-white/10 bg-[#282828] px-3.5 py-2.5 text-xs shadow-lift">
      {label !== undefined && <p className="mb-1.5 text-[11px] font-semibold text-[#b3b3b3]">{label}</p>}
      <div className="space-y-1">
        {payload.map((entry: any, idx: number) => (
          <div key={idx} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-[#b3b3b3]">
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: entry.color || entry.fill || '#b3b3b3' }} />
              {entry.name}
            </span>
            <span className="num font-bold text-white">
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
        <span key={item.label} className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#b3b3b3]">
          <span className="h-2 w-2 rounded-full" style={{ backgroundColor: item.color }} />
          {item.label}
        </span>
      ))}
    </div>
  );
}
