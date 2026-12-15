import type { Difficulty, Mode } from './types';

export function cn(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(' ');
}

export function pct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return `${(value * 100).toFixed(digits)}%`;
}

export function num(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value.toFixed(digits);
}

export function signedPp(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return `${value >= 0 ? '+' : ''}${value.toFixed(digits)}%p`;
}

export const MODE_LABELS: Record<Mode, string> = {
  read: '읽기 편차',
  device: '소자 간 편차',
  both: '둘 다',
};

export const MODE_EN: Record<Mode, string> = {
  read: 'Read variation',
  device: 'Device-to-device',
  both: 'Read + device',
};

export const MODE_COLORS: Record<Mode, string> = {
  read: '#3f6e9e',
  device: '#b87728',
  both: '#4d7b58',
};

export const BLIND_MODE_LABELS: Record<Mode, string> = {
  read: '읽기 편차만',
  device: '소자 간 편차만',
  both: '둘 다',
};

export const METHOD_LABELS: Record<string, string> = {
  fixed_1: '고정 1회',
  fixed_3: '고정 3회 다수결',
  fixed_5: '고정 5회 다수결',
  adaptive: '적응형 다수결',
  adaptive_tuned: '검증 조정 적응형',
  variation_aware: '편차 고려 학습',
  variation_aware_fixed_3: '편차 고려 + 3회 다수결',
  three_sigma: '3σ 재판정',
  none: '추가 조치 없음',
};

export const METHOD_SHORT: Record<string, string> = {
  fixed_1: '고정 1회',
  fixed_3: '고정 3회',
  fixed_5: '고정 5회',
  adaptive: '적응형',
  adaptive_tuned: '조정 적응형',
  variation_aware: '편차 고려',
  variation_aware_fixed_3: '고려+3회',
  three_sigma: '3σ',
  none: '없음',
};

export const METHOD_COLORS: Record<string, string> = {
  fixed_1: '#7d7264',
  fixed_3: '#a99c89',
  fixed_5: '#3f6e9e',
  adaptive: '#4d7b58',
  adaptive_tuned: '#4d7b58',
  variation_aware: '#c1843a',
  variation_aware_fixed_3: '#993b31',
  three_sigma: '#993b31',
};

export const METHOD_ORDER = [
  'fixed_1',
  'fixed_3',
  'fixed_5',
  'adaptive',
  'variation_aware',
  'variation_aware_fixed_3',
];

export const EXP4_METHOD_ORDER = ['fixed_1', 'fixed_3', 'fixed_5', 'adaptive_tuned', 'three_sigma'];

export const DIFFICULTY_LABELS: Record<Difficulty, string> = {
  easy: '쉬움',
  normal: '보통',
  hard: '어려움',
};

export const RELATIVE_SIZE_LABELS: Record<string, string> = {
  low: '낮음 (1~2%)',
  medium: '중간 (5~10%)',
  high: '높음 (20%)',
};

export function smallLevel(level: number): string {
  return `${Number.isInteger(level) ? level : level.toFixed(1)}%`;
}

export function normalizeLevels(levels: number[]): number[] {
  return Array.from(new Set(levels)).sort((a, b) => a - b);
}
