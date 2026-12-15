import { useMemo, useState } from 'react';
import { ArrowRight, Grid3X3, RotateCcw, Zap } from 'lucide-react';
import { Badge, Card, InfoNote, KeyValue, SectionTitle } from '../components/ui';
import { cn } from '../lib/format';
import type { ModelsFile } from '../lib/types';

interface ColumnSpec {
  id: 'A' | 'B';
  title: string;
  gp: number[];
  gm: number[];
}

// All example conductances sit exactly on the 64-level grid (step = 2.1 / 63 = 0.0333... mS).
const COLUMNS: ColumnSpec[] = [
  { id: 'A', title: '출력 열 A', gp: [2.9, 2.2, 3.4], gm: [1.9, 2.8, 2.4] },
  { id: 'B', title: '출력 열 B', gp: [1.8, 2.6, 2.1], gm: [3.1, 1.8, 2.9] },
];

const INPUT_LABELS = ['V₁', 'V₂', 'V₃'];

function fmtSigned(value: number, digits = 3): string {
  return `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(digits)}`;
}

export function PrincipleScreen({ modelsFile }: { modelsFile: ModelsFile }) {
  const spec = modelsFile.spec;
  const stepMs = spec.step_ms;

  // Single device / Ohm's law card
  const [voltage, setVoltage] = useState(0.1);
  const [levelIdx, setLevelIdx] = useState(48); // 1.4 + 48 * (2.1/63) = 3.0 mS
  const conductance = spec.g_min_ms + levelIdx * stepMs;
  const current = voltage * conductance;

  // Crossbar matrix-vector example
  const [voltages, setVoltages] = useState<number[]>([0.1, 0.15, 0.05]);

  const exampleSum = 0.1 * 3.0 + 0.2 * 1.4;

  const columnResults = useMemo(
    () =>
      COLUMNS.map((col) => {
        const iPlusTerms = voltages.map((v, i) => v * col.gp[i]);
        const iMinusTerms = voltages.map((v, i) => v * col.gm[i]);
        const deltaG = col.gp.map((g, i) => g - col.gm[i]);
        const productTerms = voltages.map((v, i) => v * deltaG[i]);
        const iPlus = iPlusTerms.reduce((a, b) => a + b, 0);
        const iMinus = iMinusTerms.reduce((a, b) => a + b, 0);
        const iOut = iPlus - iMinus;
        const rowChecks = productTerms.reduce((a, b) => a + b, 0);
        return { col, iPlusTerms, iMinusTerms, deltaG, productTerms, iPlus, iMinus, iOut, rowChecks };
      }),
    [voltages],
  );

  const setVoltageAt = (idx: number, value: number) => {
    setVoltages((prev) => prev.map((v, i) => (i === idx ? value : v)));
  };

  return (
    <div className="space-y-6">
      <SectionTitle
        eyebrow="01 · Memristor arithmetic"
        title="멤리스터는 어떻게 곱셈과 덧셈을 하는가"
        description="전도도 G에 전압 V를 걸면 옴의 법칙 I = V × G로 전류가 흐릅니다. 여러 소자의 전류를 한 도선에서 합치면 곱셈과 덧셈이 동시에 이루어집니다. 이 화면의 모든 전도도는 설정된 1.4–3.5 mS, 64단계 격자의 예시값입니다."
        right={<Badge tone="teal">잠정 설정 · 1.4–3.5 mS · 64단계</Badge>}
      />

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* 01 Ohm's law */}
        <Card className="p-5 sm:p-6 xl:col-span-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="eyebrow mb-1">Step 01</p>
              <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 text-accent-teal">
                  <Zap className="h-4 w-4" aria-hidden />
                </span>
                단일 소자: 옴의 법칙
              </h3>
            </div>
            <button
              type="button"
              onClick={() => {
                setVoltage(0.1);
                setLevelIdx(48);
              }}
              className="btn-ghost !px-2.5 !py-1.5 text-xs"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden /> 초기화
            </button>
          </div>

          <div className="mt-5 rounded-2xl border border-slate-200 bg-gradient-to-br from-slate-50 to-[#181818] p-5">
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-[15px] font-semibold text-ink-900 sm:text-lg">
              <span className="text-accent-blue">{voltage.toFixed(2)} V</span>
              <span className="text-slate-400">×</span>
              <span className="text-accent-teal">{conductance.toFixed(2)} mS</span>
              <span className="text-slate-400">=</span>
              <span className="text-accent-amber">{current.toFixed(3)} mA</span>
            </div>
            <p className="mt-2 text-xs leading-5 text-slate-500">
              전압 단위 V, 전도도 단위 mS를 쓰면 전류는 자동으로 mA가 됩니다. (V × mS = mA)
            </p>
          </div>

          <div className="mt-5 space-y-4">
            <div>
              <div className="mb-2 flex items-center justify-between text-sm">
                <label htmlFor="single-voltage" className="font-semibold text-slate-700">
                  전압 V
                </label>
                <span className="num rounded-md bg-blue-50 px-2 py-0.5 text-xs font-semibold text-accent-blue">{voltage.toFixed(2)} V</span>
              </div>
              <input
                id="single-voltage"
                type="range"
                min={0}
                max={0.5}
                step={0.01}
                value={voltage}
                onChange={(e) => setVoltage(Number(e.target.value))}
                className="lab-range blue"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-400">
                <span>0.00 V</span>
                <span>0.50 V</span>
              </div>
            </div>

            <div>
              <div className="mb-2 flex items-center justify-between text-sm">
                <label htmlFor="single-conductance" className="font-semibold text-slate-700">
                  전도도 G <span className="font-normal text-slate-400">(64단계 중 선택)</span>
                </label>
                <span className="num rounded-md bg-teal-50 px-2 py-0.5 text-xs font-semibold text-accent-teal">
                  {conductance.toFixed(2)} mS · 레벨 {levelIdx}
                </span>
              </div>
              <input
                id="single-conductance"
                type="range"
                min={0}
                max={63}
                step={1}
                value={levelIdx}
                onChange={(e) => setLevelIdx(Number(e.target.value))}
                className="lab-range"
              />
              <div className="mt-2 flex gap-[2px]" aria-hidden>
                {Array.from({ length: 64 }, (_, idx) => (
                  <button
                    key={idx}
                    type="button"
                    tabIndex={-1}
                    onClick={() => setLevelIdx(idx)}
                    title={`레벨 ${idx}: ${(spec.g_min_ms + idx * stepMs).toFixed(3)} mS`}
                    className={cn(
                      'h-5 flex-1 rounded-[2px] transition-colors',
                      idx === levelIdx ? 'bg-accent-teal ring-2 ring-accent-teal/25' : idx < levelIdx ? 'bg-teal-200' : 'bg-slate-200 hover:bg-slate-300',
                    )}
                  />
                ))}
              </div>
              <div className="mt-1.5 flex justify-between font-mono text-[10px] text-slate-400">
                <span>1.40 mS (0)</span>
                <span>63단계 · ΔG = {(stepMs).toFixed(4)} mS</span>
                <span>3.50 mS (63)</span>
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => {
                  setVoltage(0.1);
                  setLevelIdx(48);
                }}
                className="chip-btn chip-btn-idle normal-case tracking-[0.02em]"
              >
                예시 1 · 0.1 V × 3.0 mS
              </button>
              <button
                type="button"
                onClick={() => {
                  setVoltage(0.2);
                  setLevelIdx(0);
                }}
                className="chip-btn chip-btn-idle normal-case tracking-[0.02em]"
              >
                예시 2 · 0.2 V × 1.4 mS
              </button>
            </div>
          </div>

          <div className="mt-5 rounded-xl border border-amber-200/70 bg-amber-50/70 p-4">
            <div className="flex items-center justify-between gap-2">
              <p className="text-sm font-bold text-amber-950">두 전류의 합산 예시</p>
              <Badge tone="amber">0.580 mA</Badge>
            </div>
            <div className="mt-3 space-y-2 font-mono text-xs text-amber-950/90">
              <div className="flex items-center justify-between gap-3">
                <span>0.10 V × 3.00 mS</span>
                <span>= 0.300 mA</span>
              </div>
              <div className="flex items-center justify-between gap-3">
                <span>0.20 V × 1.40 mS</span>
                <span>= 0.280 mA</span>
              </div>
              <div className="h-px bg-amber-200" />
              <div className="flex items-center justify-between gap-3 font-semibold">
                <span>한 도선에서 합산</span>
                <span>= {exampleSum.toFixed(3)} mA</span>
              </div>
            </div>
            <p className="mt-2.5 text-[11px] leading-5 text-amber-900/80">
              두 예시 전도도 3.00 mS(레벨 48)와 1.40 mS(레벨 0)는 모두 64단계 격자에 정확히 들어 있습니다.
            </p>
          </div>
        </Card>

        {/* 02 Differential pair */}
        <Card className="p-5 sm:p-6 xl:col-span-7">
          <p className="eyebrow mb-1">Step 02</p>
          <h3 className="flex items-center gap-2 text-[18px] font-semibold leading-[1.3] text-ink-900">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-amber-50 text-accent-amber">
              <Grid3X3 className="h-4 w-4" aria-hidden />
            </span>
            차동 멤리스터 쌍: 음수 가중치를 표현하는 방법
          </h3>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            멤리스터의 전도도는 양수(1.4–3.5 mS)만 가능합니다. 그래서 가중치 하나를 멤리스터 두 개의 차이로 표현합니다.
            <span className="ml-1 font-semibold text-ink-900">G_eff = G₊ − G₋</span>. 한쪽에 더 큰 전도도를 프로그래밍하면 음수 가중치가 됩니다.
          </p>

          <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-[1.05fr_1fr]">
            <div className="rounded-2xl border border-slate-200 bg-ink-950 p-4 text-white">
              <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-slate-400">Differential pair · two cells</p>
              <div className="mt-4 grid grid-cols-[1fr_auto_1fr_auto_1fr] items-center gap-2">
                <div className="rounded-xl border border-blue-400/30 bg-blue-500/10 p-3">
                  <p className="font-mono text-[10px] text-accent-blue">G₊</p>
                  <p className="mt-1 num text-base font-semibold">2.90</p>
                  <p className="text-[10px] text-slate-400">mS</p>
                </div>
                <span className="font-mono text-lg text-slate-400">−</span>
                <div className="rounded-xl border border-amber-400/30 bg-amber-500/10 p-3">
                  <p className="font-mono text-[10px] text-accent-amber">G₋</p>
                  <p className="mt-1 num text-base font-semibold">1.90</p>
                  <p className="text-[10px] text-slate-400">mS</p>
                </div>
                <span className="font-mono text-lg text-slate-400">=</span>
                <div className="rounded-xl border border-teal-400/30 bg-teal-500/10 p-3">
                  <p className="font-mono text-[10px] text-accent-teal">ΔG</p>
                  <p className="mt-1 num text-base font-semibold">+1.00</p>
                  <p className="text-[10px] text-slate-400">mS</p>
                </div>
              </div>
              <div className="mt-3 flex items-center justify-between gap-2 rounded-lg bg-white/5 px-3 py-2 font-mono text-[11px] text-slate-300">
                <span>정규화 가중치</span>
                <span className="text-teal-300">r = ΔG / (G_max − G_min) = +0.476</span>
              </div>
            </div>
            <div className="space-y-3">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
                <p className="text-xs font-bold text-slate-800">가중치 → 전도도 사상</p>
                <div className="mt-2 space-y-1.5 font-mono text-[11px] leading-5 text-slate-600">
                  <p>r = clip(w / W_ref, −1, +1)</p>
                  <p>G₊ 목표 = G_min + (1+r)/2 × (G_max−G_min)</p>
                  <p>G₋ 목표 = G_min + (1−r)/2 × (G_max−G_min)</p>
                  <p className="text-slate-400">→ 가장 가까운 64단계 레벨로 반올림</p>
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-[#1f1f1f] p-3.5">
                <p className="text-xs font-bold text-slate-800">왜 차이를 쓰나</p>
                <p className="mt-1.5 text-xs leading-5 text-slate-600">
                  두 전도도의 차이에서 공통 기준값을 빼면 양수·음수 가중치를 모두 표현할 수 있습니다. 단, 두 소자에 서로 다른
                  편차가 생기면 차이에 오차가 더해집니다. 이것이 이 연구에서 분석하는 판정 흔들림의 출발점입니다.
                </p>
              </div>
            </div>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <InfoNote tone="blue" title="행렬 곱셈과의 연결">
              입력 xᵢ를 전압 Vᵢ = xᵢ · V_read로 바꾸면 한 열의 전류는 <span className="font-mono">I_j = Σᵢ Vᵢ(G₊,ij − G₋,ij)</span>입니다.
              전류를 읽어 정해진 이득으로 나누면 <span className="font-mono">Σᵢ wᵢⱼxᵢ</span>라는 가중합이 됩니다.
            </InfoNote>
            <InfoNote tone="amber" title="이 시뮬레이터의 가정">
              편향(bias)은 교차 어레이 읽기 뒤 디지털로 더합니다. 읽기 전압은 원리 화면의 예시 값이며, 실제 추론은 정규화된 전도도 차이로 계산하므로 특정 전압에 종속되지 않습니다.
            </InfoNote>
          </div>
        </Card>
      </div>

      {/* 03 Crossbar */}
      <Card className="overflow-hidden">
        <div className="border-b border-slate-100 px-5 py-5 sm:px-6">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="eyebrow mb-1">Step 03 · Matrix-vector multiplication</p>
              <h3 className="text-[18px] font-semibold leading-[1.3] text-ink-900">교차 어레이에서 3개 전압 × 2개 출력 열 계산하기</h3>
              <p className="mt-1.5 max-w-3xl text-sm leading-6 text-slate-500">
                전압 슬라이더를 움직이면 각 셀의 전류, 열의 합, 차동 출력 전류가 단계별로 다시 계산됩니다. 각 셀의 전도도 쌍은
                모두 1.4–3.5 mS, 64단계 격자 위의 예시값입니다.
              </p>
            </div>
            <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2">
              <span className="font-mono text-[11px] text-slate-500">I_out = Σᵢ Vᵢ · ΔGᵢ</span>
              <span className="font-mono text-[10px] text-slate-400">[mA]</span>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-0 xl:grid-cols-[300px_1fr]">
          {/* Input voltages */}
          <div className="min-w-0 border-b border-slate-100 bg-slate-50/60 p-5 sm:p-6 xl:border-b-0 xl:border-r">
            <p className="eyebrow mb-3">입력 전압 설정</p>
            <div className="space-y-5">
              {voltages.map((v, i) => (
                <div key={i}>
                  <div className="mb-2 flex items-center justify-between">
                    <label htmlFor={`crossbar-v-${i}`} className="text-sm font-semibold text-slate-700">
                      {INPUT_LABELS[i]} <span className="font-normal text-slate-400">= x{i + 1} × V_read</span>
                    </label>
                    <span className="num rounded-md border border-blue-100 bg-blue-50 px-2 py-0.5 text-xs font-semibold text-accent-blue">
                      {v.toFixed(2)} V
                    </span>
                  </div>
                  <input
                    id={`crossbar-v-${i}`}
                    type="range"
                    min={0}
                    max={0.2}
                    step={0.01}
                    value={v}
                    onChange={(e) => setVoltageAt(i, Number(e.target.value))}
                    className="lab-range blue"
                  />
                </div>
              ))}
            </div>
            <div className="mt-5 rounded-xl border border-slate-200 bg-[#1f1f1f] p-3.5">
              <p className="text-[11px] font-bold text-slate-700">행렬-벡터 곱으로 보기</p>
              <div className="mt-2.5 flex items-center gap-2 font-mono text-[11px] leading-5 text-slate-600">
                <div className="rounded-lg border border-blue-200 bg-blue-50 px-2.5 py-2 text-accent-blue">
                  {voltages.map((v, i) => (
                    <div key={i}>{v.toFixed(2)}</div>
                  ))}
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-2">
                  <div className="mb-1 text-[9px] uppercase tracking-wider text-slate-400">ΔG [mS]</div>
                  {COLUMNS[0].gp.map((_, row) => (
                    <div key={row} className="whitespace-nowrap">
                      [{COLUMNS.map((c) => fmtSigned(c.gp[row] - c.gm[row], 1)).join(', ')}]
                    </div>
                  ))}
                </div>
                <span className="text-slate-400">=</span>
                <div className="rounded-lg border border-teal-200 bg-teal-50 px-2.5 py-2 text-teal-800">
                  {columnResults.map((r) => (
                    <div key={r.col.id}>{fmtSigned(r.iOut)}</div>
                  ))}
                  <div className="mt-0.5 text-[9px] text-teal-600">mA</div>
                </div>
              </div>
            </div>
          </div>

          {/* Column calculations */}
          <div className="min-w-0 p-5 sm:p-6">
            <div className="scrollbar-thin overflow-x-auto pb-2">
              <div className="min-w-[760px]">
                <div className="grid grid-cols-[150px_repeat(2,minmax(0,1fr))] gap-3">
                  <div className="px-2 py-1 font-mono text-[10px] uppercase tracking-[0.14em] text-slate-400">입력 행 →</div>
                  {columnResults.map(({ col }) => (
                    <div key={col.id} className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5">
                      <div className="flex items-center justify-between">
                        <p className="text-xs font-bold text-ink-900">{col.title}</p>
                        <Badge tone="slate">차동 쌍</Badge>
                      </div>
                      <p className="mt-1 font-mono text-[10px] text-slate-400">
                        G₊ = [{col.gp.join(', ')}] · G₋ = [{col.gm.join(', ')}] mS
                      </p>
                    </div>
                  ))}

                  {[0, 1, 2].map((row) => (
                    <div key={row} className="contents">
                      <div className="flex flex-col justify-center rounded-xl border border-blue-100 bg-blue-50/60 px-3 py-3">
                        <span className="font-mono text-sm font-semibold text-accent-blue">{INPUT_LABELS[row]} = {voltages[row].toFixed(2)} V</span>
                        <span className="mt-1 text-[11px] text-slate-500">입력 뉴런 {row + 1}의 전압</span>
                      </div>
                      {columnResults.map(({ col, deltaG, productTerms }) => (
                        <div key={`${row}-${col.id}`} className="rounded-xl border border-slate-200 bg-[#1f1f1f] px-3.5 py-3">
                          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-slate-600">
                            <span>
                              G₊ <b className="text-accent-blue">{col.gp[row].toFixed(2)}</b>
                            </span>
                            <span>
                              G₋ <b className="text-accent-amber">{col.gm[row].toFixed(2)}</b>
                            </span>
                            <span className="text-slate-300">→</span>
                            <span>
                              ΔG = <b className="text-ink-900">{fmtSigned(deltaG[row], 2)}</b> mS
                            </span>
                          </div>
                          <div className="mt-2 flex items-center justify-between rounded-lg bg-slate-50 px-2.5 py-1.5 font-mono text-xs">
                            <span className="text-slate-500">
                              {voltages[row].toFixed(2)} V × {fmtSigned(deltaG[row], 2)} mS
                            </span>
                            <span className="font-semibold text-accent-teal">{fmtSigned(productTerms[row])} mA</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  ))}

                  {/* Sum row */}
                  <div className="flex items-center rounded-xl bg-[#242424] px-3 py-3 text-xs font-bold text-white">
                    Σ 행 전류 합
                  </div>
                  {columnResults.map(({ col, iPlus, iMinus, iOut, rowChecks }) => (
                    <div key={`sum-${col.id}`} className="rounded-xl border border-ink-800 bg-ink-950 px-3.5 py-3 text-white">
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="font-mono text-[11px] text-slate-400">I₊ 합 = {iPlus.toFixed(3)} mA</span>
                        <span className="font-mono text-[11px] text-slate-400">I₋ 합 = {iMinus.toFixed(3)} mA</span>
                      </div>
                      <div className="mt-2 flex items-baseline justify-between gap-2">
                        <span className="text-xs text-slate-300">I_out = I₊ − I₋</span>
                        <span className="num text-lg font-semibold text-teal-300">{fmtSigned(iOut)} mA</span>
                      </div>
                      <div className="mt-1 flex items-center justify-between text-[10px] text-slate-500">
                        <span>Σ VᵢΔGᵢ 검산</span>
                        <span className="font-mono">{fmtSigned(rowChecks)} mA</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Steps */}
            <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {[
                { n: '1', title: '전압 입력', text: '입력 뉴런 값을 전압 Vᵢ로 바꿉니다. 예: xᵢ × 0.1 V.' },
                { n: '2', title: '셀 전류 계산', text: '옴의 법칙으로 각 소자의 전류 I₊, I₋를 구합니다.' },
                { n: '3', title: '열에서 합산', text: '같은 열의 전류를 모두 더해 I₊ 합과 I₋ 합을 만듭니다.' },
                { n: '4', title: '차동 읽기', text: 'I_out = I₊ − I₋. 이 값이 가중합 Σ wᵢⱼxᵢ에 비례합니다.' },
              ].map((s) => (
                <div key={s.n} className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5">
                  <div className="flex items-center gap-2">
                    <span className="flex h-5 w-5 items-center justify-center rounded-full bg-white/10 font-mono text-[10px] font-semibold text-white">{s.n}</span>
                    <p className="text-xs font-bold text-slate-800">{s.title}</p>
                  </div>
                  <p className="mt-1.5 text-[12px] leading-5 text-slate-500">{s.text}</p>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="border-t border-slate-100 bg-slate-50/50 px-5 py-4 sm:px-6">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-500">
              <span className="font-semibold text-slate-700">현재 정규화 차동 전도도 r = ΔG / 2.1 mS</span>
              {columnResults.map(({ col, deltaG }) => (
                <span key={col.id} className="rounded-md border border-slate-200 bg-[#1f1f1f] px-2 py-1">
                  {col.id}: [{deltaG.map((d) => (d / spec.span_ms).toFixed(3)).join(', ')}]
                </span>
              ))}
              <ArrowRight className="h-3.5 w-3.5 text-slate-300" aria-hidden />
              <span>신경망 가중치 행렬</span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setVoltages([0.1, 0.15, 0.05])}
                className="btn-secondary !px-3 !py-2 text-xs"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden /> 입력 전압 초기화
              </button>
            </div>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card className="p-5">
          <p className="eyebrow mb-2">Reading the numbers</p>
          <h4 className="text-sm font-bold text-ink-900">이 화면에서 확인할 것</h4>
          <ul className="mt-2 space-y-2 text-[13px] leading-6 text-slate-600">
            <li>• 같은 전압에서 전도도가 2배가 되면 전류도 2배가 됩니다. (곱셈)</li>
            <li>• 한 열에 들어오는 전류는 모두 더해집니다. (덧셈)</li>
            <li>• G₊보다 G₋가 크면 차동 출력 전류가 음수가 됩니다. (음수 가중치)</li>
          </ul>
        </Card>
        <Card className="p-5">
          <p className="eyebrow mb-2">Unit convention</p>
          <h4 className="text-sm font-bold text-ink-900">단위 약속</h4>
          <div className="mt-3 space-y-1">
            <KeyValue label="전압">V</KeyValue>
            <KeyValue label="전도도">mS</KeyValue>
            <KeyValue label="전류">mA = V × mS</KeyValue>
          </div>
          <p className="mt-2 text-[11px] leading-5 text-slate-400">예: 0.1 V × 3.0 mS = 0.30 mA</p>
        </Card>
        <Card className="p-5">
          <p className="eyebrow mb-2">From device to network</p>
          <h4 className="text-sm font-bold text-ink-900">화면 1 → 화면 2</h4>
          <p className="mt-2 text-[13px] leading-6 text-slate-600">
            실제 신경망은 784개 입력 → 128개 은닉 뉴런 → 10개 출력 뉴런의 세 층으로 계산합니다. 다음 화면에서 직접 손글씨를 그려
            이 멤리스터 칩이 숫자를 어떻게 판정하는지 확인할 수 있습니다.
          </p>
        </Card>
      </div>
    </div>
  );
}
