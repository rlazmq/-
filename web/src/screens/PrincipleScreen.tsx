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
        title="멤리스터는 어떻게 곱셈과 덧셈을 하는가"
        description="전도도 G에 전압 V를 걸면 옴의 법칙 I = V × G로 전류가 흐릅니다. 여러 소자의 전류를 한 도선에서 합치면 곱셈과 덧셈이 동시에 이루어집니다. 이 화면의 모든 전도도는 설정된 1.4–3.5 mS, 64단계 격자의 예시값입니다."
        right={<Badge tone="teal">잠정 설정 · 1.4–3.5 mS · 64단계</Badge>}
      />

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* 01 Ohm's law */}
        <Card className="pt-5 sm:pt-6 xl:col-span-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h3 className="font-display text-[19px] font-bold leading-[1.4] text-ink-900">단일 소자: 옴의 법칙</h3>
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

          <div className="mt-5 border-y border-[#bfb4a3] py-4">
            <div className="num flex flex-wrap items-center gap-x-2.5 gap-y-1 font-display text-[21px] font-bold text-ink-900 sm:text-[24px]">
              <span className="text-accent-blue">{voltage.toFixed(2)} V</span>
              <span className="font-normal text-slate-500">×</span>
              <span className="text-accent-teal">{conductance.toFixed(2)} mS</span>
              <span className="font-normal text-slate-500">=</span>
              <span className="text-accent-amber">{current.toFixed(3)} mA</span>
            </div>
            <p className="mt-2 text-xs leading-5 text-slate-500">
              전압 단위 V, 전도도 단위 mS를 쓰면 전류는 자동으로 mA가 됩니다. (V × mS = mA)
            </p>
          </div>

          <div className="mt-5 space-y-4">
            <div>
              <div className="mb-2 flex items-center justify-between text-[13px]">
                <label htmlFor="single-voltage" className="font-medium text-slate-700">
                  전압 V
                </label>
                <span className="num text-[13px] font-semibold text-accent-blue">{voltage.toFixed(2)} V</span>
              </div>
              <input
                id="single-voltage"
                type="range"
                min={0}
                max={0.5}
                step={0.01}
                value={voltage}
                onChange={(e) => setVoltage(Number(e.target.value))}
                className="w-full"
              />
              <div className="num mt-1 flex justify-between text-[10.5px] text-slate-500">
                <span>0.00 V</span>
                <span>0.50 V</span>
              </div>
            </div>

            <div>
              <div className="mb-2 flex items-center justify-between text-[13px]">
                <label htmlFor="single-conductance" className="font-medium text-slate-700">
                  전도도 G <span className="font-normal text-slate-500">(64단계 중 선택)</span>
                </label>
                <span className="num text-[13px] font-semibold text-accent-teal">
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
                className="w-full"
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
                      'h-5 flex-1 rounded-none transition-colors',
                      idx === levelIdx ? 'bg-accent-teal' : idx < levelIdx ? 'bg-[#c6d3c1]' : 'bg-[#e0d8cb] hover:bg-[#cfc4b4]',
                    )}
                  />
                ))}
              </div>
              <div className="num mt-1.5 flex justify-between text-[10.5px] text-slate-500">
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
                className="chip-btn normal-case"
              >
                예시 1 · 0.1 V × 3.0 mS
              </button>
              <button
                type="button"
                onClick={() => {
                  setVoltage(0.2);
                  setLevelIdx(0);
                }}
                className="chip-btn normal-case"
              >
                예시 2 · 0.2 V × 1.4 mS
              </button>
            </div>
          </div>

          <div className="mt-5 border-t-2 border-t-[#9e631f] pt-3.5">
            <div className="flex items-center justify-between gap-2">
              <p className="font-display text-[16px] font-bold text-ink-900">두 전류의 합산 예시</p>
              <Badge tone="amber">0.580 mA</Badge>
            </div>
            <div className="num mt-3 space-y-1.5 text-[12.5px] leading-[1.8] text-slate-700">
              <div className="flex items-center justify-between gap-3">
                <span>0.10 V × 3.00 mS</span>
                <span>= 0.300 mA</span>
              </div>
              <div className="flex items-center justify-between gap-3">
                <span>0.20 V × 1.40 mS</span>
                <span>= 0.280 mA</span>
              </div>
              <div className="h-px bg-[#d5cbbb]" />
              <div className="flex items-center justify-between gap-3 font-semibold">
                <span>한 도선에서 합산</span>
                <span>= {exampleSum.toFixed(3)} mA</span>
              </div>
            </div>
            <p className="mt-2.5 text-[11.5px] leading-[1.7] text-slate-500">
              두 예시 전도도 3.00 mS(레벨 48)와 1.40 mS(레벨 0)는 모두 64단계 격자에 정확히 들어 있습니다.
            </p>
          </div>
        </Card>

        {/* 02 Differential pair */}
        <Card className="pt-5 sm:pt-6 xl:col-span-7">
          <h3 className="font-display text-[19px] font-bold leading-[1.4] text-ink-900">차동 멤리스터 쌍: 음수 가중치를 표현하는 방법</h3>
          <p className="mt-2 text-sm leading-6 text-slate-600">
            멤리스터의 전도도는 양수(1.4–3.5 mS)만 가능합니다. 그래서 가중치 하나를 멤리스터 두 개의 차이로 표현합니다.
            <span className="ml-1 font-semibold text-ink-900">G_eff = G₊ − G₋</span>. 한쪽에 더 큰 전도도를 프로그래밍하면 음수 가중치가 됩니다.
          </p>

          <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-[1.05fr_1fr]">
            <div className="rounded-[2px] border border-[#c5d2dd] bg-[#eef2f5] p-4 text-ink-900">
              <p className="text-[11px] font-medium text-slate-500">차동 쌍 · 두 소자</p>
              <div className="mt-4 grid grid-cols-[1fr_auto_1fr_auto_1fr] items-center gap-2">
                <div className="rounded-[2px] border border-[#a9bccd] bg-[#fbf8f1] p-3">
                  <p className="text-[11px] font-semibold text-accent-blue">G₊</p>
                  <p className="num mt-1 font-display text-[20px] font-bold leading-none">2.90</p>
                  <p className="mt-0.5 text-[11px] text-slate-500">mS</p>
                </div>
                <span className="text-[17px] text-slate-500">−</span>
                <div className="rounded-[2px] border border-[#d2b583] bg-[#fbf8f1] p-3">
                  <p className="text-[11px] font-semibold text-accent-amber">G₋</p>
                  <p className="num mt-1 font-display text-[20px] font-bold leading-none">1.90</p>
                  <p className="mt-0.5 text-[11px] text-slate-500">mS</p>
                </div>
                <span className="text-[17px] text-slate-500">=</span>
                <div className="rounded-[2px] border border-[#d5a595] bg-[#fbf2ed] p-3">
                  <p className="text-[11px] font-semibold text-accent-teal">ΔG</p>
                  <p className="num mt-1 font-display text-[20px] font-bold leading-none">+1.00</p>
                  <p className="mt-0.5 text-[11px] text-slate-500">mS</p>
                </div>
              </div>
              <div className="mt-3 flex flex-wrap items-center justify-between gap-x-2 gap-y-1 border-t border-[#c5d2dd] pt-2.5 text-[11.5px] text-slate-600">
                <span>정규화 가중치</span>
                <span className="num font-semibold text-ink-900">r = ΔG / (G_max − G_min) = +0.476</span>
              </div>
            </div>
            <div className="space-y-4">
              <div className="border-t border-[#c9beae] pt-3">
                <p className="text-[12.5px] font-semibold text-ink-900">가중치 → 전도도 사상</p>
                <div className="num mt-2 space-y-1 text-[12px] leading-[1.8] text-slate-600">
                  <p>r = clip(w / W_ref, −1, +1)</p>
                  <p>G₊ 목표 = G_min + (1+r)/2 × (G_max−G_min)</p>
                  <p>G₋ 목표 = G_min + (1−r)/2 × (G_max−G_min)</p>
                  <p className="text-slate-500">→ 가장 가까운 64단계 레벨로 반올림</p>
                </div>
              </div>
              <div className="border-t border-[#c9beae] pt-3">
                <p className="text-[12.5px] font-semibold text-ink-900">왜 차이를 쓰나</p>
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
        <div className="border-b border-[#d5cbbb] py-5">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <h3 className="font-display text-[19px] font-bold leading-[1.4] text-ink-900">교차 어레이에서 3개 전압 × 2개 출력 열 계산하기</h3>
              <p className="mt-1.5 max-w-3xl text-sm leading-6 text-slate-500">
                전압 슬라이더를 움직이면 각 셀의 전류, 열의 합, 차동 출력 전류가 단계별로 다시 계산됩니다. 각 셀의 전도도 쌍은
                모두 1.4–3.5 mS, 64단계 격자 위의 예시값입니다.
              </p>
            </div>
            <div className="flex items-center gap-2 rounded-[2px] border border-[#d5cbbb] px-3 py-1.5">
              <span className="num text-[12px] text-slate-600">I_out = Σᵢ Vᵢ · ΔGᵢ</span>
              <span className="text-[10.5px] text-slate-500">[mA]</span>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-0 xl:grid-cols-[300px_1fr]">
          {/* Input voltages */}
          <div className="min-w-0 border-b border-[#d5cbbb] p-5 sm:p-6 xl:border-b-0 xl:border-r xl:border-r-[#d5cbbb]">
            <div className="space-y-5">
              {voltages.map((v, i) => (
                <div key={i}>
                  <div className="mb-2 flex items-center justify-between">
                    <label htmlFor={`crossbar-v-${i}`} className="text-[13px] font-medium text-slate-700">
                      {INPUT_LABELS[i]} <span className="font-normal text-slate-500">= x{i + 1} × V_read</span>
                    </label>
                    <span className="num text-[13px] font-semibold text-accent-blue">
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
                    className="w-full"
                  />
                </div>
              ))}
            </div>
            <div className="mt-5 border-t border-[#c9beae] pt-3">
              <p className="text-[12px] font-semibold text-ink-900">행렬-벡터 곱으로 보기</p>
              <div className="num mt-2.5 flex items-center gap-2 overflow-x-auto text-[12px] leading-[1.9] text-slate-600">
                <div className="rounded-[2px] border border-[#c0d0db] bg-[#eef2f5] px-2.5 py-2 text-accent-blue">
                  {voltages.map((v, i) => (
                    <div key={i}>{v.toFixed(2)}</div>
                  ))}
                </div>
                <div className="rounded-[2px] border border-[#cfc4b4] px-2.5 py-2">
                  <div className="mb-1 text-[10.5px] text-slate-500">ΔG [mS]</div>
                  {COLUMNS[0].gp.map((_, row) => (
                    <div key={row} className="whitespace-nowrap">
                      [{COLUMNS.map((c) => fmtSigned(c.gp[row] - c.gm[row], 1)).join(', ')}]
                    </div>
                  ))}
                </div>
                <span className="font-normal text-slate-500">=</span>
                <div className="rounded-[2px] border border-[#c6d3c1] bg-[#f1f4ee] px-2.5 py-2 text-[#3f543a]">
                  {columnResults.map((r) => (
                    <div key={r.col.id}>{fmtSigned(r.iOut)}</div>
                  ))}
                  <div className="mt-0.5 text-[10.5px] text-[#4d6647]">mA</div>
                </div>
              </div>
            </div>
          </div>

          {/* Column calculations */}
          <div className="min-w-0 p-5 sm:p-6">
            <div className="scrollbar-thin overflow-x-auto pb-2">
              <div className="min-w-[760px]">
                <div className="grid grid-cols-[150px_repeat(2,minmax(0,1fr))] gap-3">
                  <div className="px-2 py-1 text-[11px] text-slate-500">입력 행 →</div>
                  {columnResults.map(({ col }) => (
                    <div key={col.id} className="border-t border-[#bfb4a3] px-1 pt-2.5">
                      <div className="flex items-center justify-between">
                        <p className="text-[12.5px] font-semibold text-ink-900">{col.title}</p>
                        <Badge tone="slate">차동 쌍</Badge>
                      </div>
                      <p className="num mt-1 text-[10.5px] leading-[1.6] text-slate-500">
                        G₊ = [{col.gp.join(', ')}] · G₋ = [{col.gm.join(', ')}] mS
                      </p>
                    </div>
                  ))}

                  {[0, 1, 2].map((row) => (
                    <div key={row} className="contents">
                      <div className="flex flex-col justify-center border-t border-[#c5d2dd] px-1 pt-2.5">
                        <span className="num text-[13px] font-semibold text-accent-blue">{INPUT_LABELS[row]} = {voltages[row].toFixed(2)} V</span>
                        <span className="mt-1 text-[11px] text-slate-500">입력 뉴런 {row + 1}의 전압</span>
                      </div>
                      {columnResults.map(({ col, deltaG, productTerms }) => (
                        <div key={`${row}-${col.id}`} className="border-t border-[#ddd4c6] px-1 pt-2.5">
                          <div className="num flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-slate-600">
                            <span>
                              G₊ <b className="text-accent-blue">{col.gp[row].toFixed(2)}</b>
                            </span>
                            <span>
                              G₋ <b className="text-accent-amber">{col.gm[row].toFixed(2)}</b>
                            </span>
                            <span className="text-slate-500">→</span>
                            <span>
                              ΔG = <b className="text-ink-900">{fmtSigned(deltaG[row], 2)}</b> mS
                            </span>
                          </div>
                          <div className="num mt-2 flex items-center justify-between border-t border-dashed border-[#d5cbbb] pt-1.5 text-[11.5px]">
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
                  <div className="flex items-center border-t-2 border-[#231f1b] px-1 pt-2.5 text-[12.5px] font-semibold text-ink-900">
                    Σ 행 전류 합
                  </div>
                  {columnResults.map(({ col, iPlus, iMinus, iOut, rowChecks }) => (
                    <div key={`sum-${col.id}`} className="rounded-[2px] border border-[#231f1b] bg-[#f0eae0] px-3.5 py-3 text-ink-900">
                      <div className="flex items-baseline justify-between gap-2">
                        <span className="num text-[11.5px] text-slate-600">I₊ 합 = {iPlus.toFixed(3)} mA</span>
                        <span className="num text-[11.5px] text-slate-600">I₋ 합 = {iMinus.toFixed(3)} mA</span>
                      </div>
                      <div className="mt-2 flex items-baseline justify-between gap-2">
                        <span className="text-[12.5px] text-ink-900">I_out = I₊ − I₋</span>
                        <span className="num font-display text-[20px] font-bold leading-none text-[#9c3924]">{fmtSigned(iOut)} mA</span>
                      </div>
                      <div className="mt-1.5 flex items-center justify-between text-[10.5px] text-slate-500">
                        <span>Σ VᵢΔGᵢ 검산</span>
                        <span className="num">{fmtSigned(rowChecks)} mA</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Steps */}
            <div className="mt-5 grid grid-cols-1 gap-x-5 gap-y-5 sm:grid-cols-2 xl:grid-cols-4">
              {[
                { n: '1', title: '전압 입력', text: '입력 뉴런 값을 전압 Vᵢ로 바꿉니다. 예: xᵢ × 0.1 V.' },
                { n: '2', title: '셀 전류 계산', text: '옴의 법칙으로 각 소자의 전류 I₊, I₋를 구합니다.' },
                { n: '3', title: '열에서 합산', text: '같은 열의 전류를 모두 더해 I₊ 합과 I₋ 합을 만듭니다.' },
                { n: '4', title: '차동 읽기', text: 'I_out = I₊ − I₋. 이 값이 가중합 Σ wᵢⱼxᵢ에 비례합니다.' },
              ].map((s) => (
                <div key={s.n} className="border-t border-[#c9beae] pt-3">
                  <div className="flex items-baseline gap-2">
                    <span className="num font-display text-[15px] font-bold text-[#9c3924]">{s.n}</span>
                    <p className="text-[12.5px] font-semibold text-ink-900">{s.title}</p>
                  </div>
                  <p className="mt-1 text-[12px] leading-[1.7] text-slate-500">{s.text}</p>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="border-t border-[#d5cbbb] px-5 py-4 sm:px-6">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-2 text-[11.5px] text-slate-500">
              <span className="font-semibold text-slate-700">현재 정규화 차동 전도도 r = ΔG / 2.1 mS</span>
              {columnResults.map(({ col, deltaG }) => (
                <span key={col.id} className="num rounded-[2px] border border-[#d5cbbb] px-1.5 py-0.5">
                  {col.id}: [{deltaG.map((d) => (d / spec.span_ms).toFixed(3)).join(', ')}]
                </span>
              ))}
              <span aria-hidden className="text-slate-500">→</span>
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

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <Card className="pt-4">
          <h4 className="font-display text-[16px] font-bold leading-[1.45] text-ink-900">이 화면에서 확인할 것</h4>
          <ul className="mt-2 space-y-2 text-[13px] leading-6 text-slate-600">
            <li>• 같은 전압에서 전도도가 2배가 되면 전류도 2배가 됩니다. (곱셈)</li>
            <li>• 한 열에 들어오는 전류는 모두 더해집니다. (덧셈)</li>
            <li>• G₊보다 G₋가 크면 차동 출력 전류가 음수가 됩니다. (음수 가중치)</li>
          </ul>
        </Card>
        <Card className="pt-4">
          <h4 className="font-display text-[16px] font-bold leading-[1.45] text-ink-900">단위 약속</h4>
          <div className="mt-3 space-y-1">
            <KeyValue label="전압">V</KeyValue>
            <KeyValue label="전도도">mS</KeyValue>
            <KeyValue label="전류">mA = V × mS</KeyValue>
          </div>
          <p className="mt-2 text-[12px] leading-5 text-slate-500">예: 0.1 V × 3.0 mS = 0.30 mA</p>
        </Card>
        <Card className="pt-4">
          <h4 className="font-display text-[16px] font-bold leading-[1.45] text-ink-900">화면 1 → 화면 2</h4>
          <p className="mt-2 text-[13px] leading-6 text-slate-600">
            실제 신경망은 784개 입력 → 128개 은닉 뉴런 → 10개 출력 뉴런의 세 층으로 계산합니다. 다음 화면에서 직접 손글씨를 그려
            이 멤리스터 칩이 숫자를 어떻게 판정하는지 확인할 수 있습니다.
          </p>
        </Card>
      </div>
    </div>
  );
}
