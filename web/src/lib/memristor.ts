import { Mulberry32 } from './rng';
import type { ModelJson, ModelKey, ModelLayerJson, ModelSpec, ModelsFile } from './types';

/**
 * Browser implementation of the Python memristor read model.
 *
 * - 64-level quantized differential conductance pairs (G+ - G-)
 * - Device noise drawn once per chip for every cell (fixed)
 * - Fresh read noise realised through truncated-normal cell moments propagated
 *   to each layer's preactivation (Gaussian, matching Python's ChipReadModel)
 * - Biases added digitally after the crossbar readout
 *
 * All heavy loops use Float64Array to mirror NumPy's float64 calculations.
 */

const SQRT_2PI_INV = 1 / Math.sqrt(2 * Math.PI);

export interface ProgrammedLayer {
  name: string;
  inDim: number;
  outDim: number;
  wRef: number;
  bias: Float64Array;
  gProgPlus: Float64Array;
  gProgMinus: Float64Array;
}

export interface WebModel {
  key: ModelKey;
  label: string;
  description: string;
  layers: ProgrammedLayer[];
  spec: ModelSpec;
}

export interface ChipLayer extends ProgrammedLayer {
  gChipPlus: Float64Array;
  gChipMinus: Float64Array;
  deviceClipped: number;
}

export interface WebChip {
  modelKey: ModelKey;
  spec: ModelSpec;
  deviceStd: number;
  layers: ChipLayer[];
  clippedCells: number;
  totalCells: number;
  realizedOffsetMeanPct: number;
  realizedOffsetSdPct: number;
  realizedAbsOffsetMeanPct: number;
}

export interface LayerMoments {
  wEff: Float64Array;
  meanCoeff: Float64Array | null;
  varCoeff: Float64Array | null;
}

export interface ReadSession {
  model: WebModel;
  chip: WebChip;
  readStd: number;
  layers: LayerMoments[];
  expectedReadClippedCells: number;
}

export interface ReadResult {
  logits: number[];
  probs: number[];
  top1: number;
  top2: number;
  s1: number;
  s2: number;
  margin: number;
}

function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

function quantizeLevel(gRaw: number, lo: number, step: number, levels: number): number {
  const idx = clamp(Math.floor((gRaw - lo) / step + 0.5), 0, levels - 1);
  return lo + idx * step;
}

function programLayer(layerJson: ModelLayerJson, spec: ModelSpec): ProgrammedLayer {
  const n = layerJson.out_dim * layerJson.in_dim;
  const gProgPlus = new Float64Array(n);
  const gProgMinus = new Float64Array(n);
  const lo = spec.g_min_ms;
  const hi = spec.g_max_ms;
  const span = spec.span_ms;
  const step = spec.step_ms;
  const levels = spec.levels;
  const wRef = layerJson.w_ref;
  for (let k = 0; k < n; k++) {
    const r = clamp(layerJson.weights[k] / wRef, -1, 1);
    const plusTarget = lo + ((1 + r) / 2) * span;
    const minusTarget = lo + ((1 - r) / 2) * span;
    const plusRaw = clamp(plusTarget, lo, hi);
    const minusRaw = clamp(minusTarget, lo, hi);
    gProgPlus[k] = quantizeLevel(plusRaw, lo, step, levels);
    gProgMinus[k] = quantizeLevel(minusRaw, lo, step, levels);
  }
  return {
    name: layerJson.name,
    inDim: layerJson.in_dim,
    outDim: layerJson.out_dim,
    wRef,
    bias: Float64Array.from(layerJson.bias),
    gProgPlus,
    gProgMinus,
  };
}

export function buildWebModel(key: ModelKey, modelJson: ModelJson, spec: ModelSpec): WebModel {
  return {
    key,
    label: modelJson.label,
    description: modelJson.description,
    layers: modelJson.layers.map((layer) => programLayer(layer, spec)),
    spec,
  };
}

export function buildWebModels(modelsFile: ModelsFile): Record<ModelKey, WebModel> {
  return {
    baseline: buildWebModel('baseline', modelsFile.models.baseline, modelsFile.spec),
    variation_aware: buildWebModel('variation_aware', modelsFile.models.variation_aware, modelsFile.spec),
  };
}

/** Create one virtual chip. Device noise is drawn per cell once, then fixed. */
export function createWebChip(model: WebModel, deviceStd: number, seed: number): WebChip {
  const spec = model.spec;
  const rng = new Mulberry32(seed);
  const lo = spec.g_min_ms;
  const hi = spec.g_max_ms;
  let clippedCells = 0;
  let totalCells = 0;
  let offsetSum = 0;
  let offsetSqSum = 0;
  let absOffsetSum = 0;
  const layers: ChipLayer[] = model.layers.map((layer) => {
    const n = layer.gProgPlus.length;
    const gChipPlus = new Float64Array(n);
    const gChipMinus = new Float64Array(n);
    let deviceClipped = 0;
    if (deviceStd > 0) {
      // Same draw order as Python: whole plus matrix, then whole minus matrix, per layer.
      const epsPlus = rng.normalArray(n);
      const epsMinus = rng.normalArray(n);
      for (let k = 0; k < n; k++) {
        const rawP = layer.gProgPlus[k] * (1 + epsPlus[k] * deviceStd);
        const rawM = layer.gProgMinus[k] * (1 + epsMinus[k] * deviceStd);
        if (rawP < lo || rawP > hi) deviceClipped++;
        if (rawM < lo || rawM > hi) deviceClipped++;
        const gP = clamp(rawP, lo, hi);
        const gM = clamp(rawM, lo, hi);
        gChipPlus[k] = gP;
        gChipMinus[k] = gM;
        const oP = ((gP - layer.gProgPlus[k]) / layer.gProgPlus[k]) * 100;
        const oM = ((gM - layer.gProgMinus[k]) / layer.gProgMinus[k]) * 100;
        offsetSum += oP + oM;
        offsetSqSum += oP * oP + oM * oM;
        absOffsetSum += Math.abs(oP) + Math.abs(oM);
      }
    } else {
      gChipPlus.set(layer.gProgPlus);
      gChipMinus.set(layer.gProgMinus);
    }
    clippedCells += deviceClipped;
    totalCells += 2 * n;
    return { ...layer, gChipPlus, gChipMinus, deviceClipped };
  });
  const mean = totalCells > 0 ? offsetSum / totalCells : 0;
  const variance = totalCells > 0 ? Math.max(0, offsetSqSum / totalCells - mean * mean) : 0;
  return {
    modelKey: model.key,
    spec,
    deviceStd,
    layers,
    clippedCells,
    totalCells,
    realizedOffsetMeanPct: mean,
    realizedOffsetSdPct: Math.sqrt(variance),
    realizedAbsOffsetMeanPct: totalCells > 0 ? absOffsetSum / totalCells : 0,
  };
}

/** High-precision normal CDF (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7). */
export function normCdf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const poly =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erf = sign * (1 - poly * Math.exp(-z * z));
  return 0.5 * (1 + erf);
}

export function normPdf(x: number): number {
  return SQRT_2PI_INV * Math.exp(-0.5 * x * x);
}

/**
 * Moments of clip(g * (1 + eps), lo, hi) where eps ~ N(0, sd^2).
 * Returns [mean_shift, variance, clipping_probability].
 */
export function clippedNormalMoments(
  g: number,
  sd: number,
  lo: number,
  hi: number,
): [number, number, number] {
  if (sd <= 0) return [0, 0, 0];
  const l = lo / g;
  const u = hi / g;
  const a = (l - 1) / sd;
  const b = (u - 1) / sd;
  const phiA = normCdf(a);
  const phiB = normCdf(b);
  const pdfA = normPdf(a);
  const pdfB = normPdf(b);
  const delta = phiB - phiA;
  const pClip = phiA + (1 - phiB);
  const ex = l * phiA + u * (1 - phiB) + delta + sd * (pdfA - pdfB);
  const ex2 =
    l * l * phiA +
    u * u * (1 - phiB) +
    delta +
    2 * sd * (pdfA - pdfB) +
    sd * sd * (delta + a * pdfA - b * pdfB);
  const meanY = g * ex;
  const secondY = g * g * ex2;
  return [meanY - g, Math.max(0, secondY - meanY * meanY), pClip];
}

/** Precompute read-noise moment matrices for a chip and read noise level. */
export function buildReadSession(model: WebModel, chip: WebChip, readStd: number): ReadSession {
  const spec = chip.spec;
  const lo = spec.g_min_ms;
  const hi = spec.g_max_ms;
  const span = spec.span_ms;
  let expectedReadClippedCells = 0;
  const layers: LayerMoments[] = chip.layers.map((layer) => {
    const n = layer.gChipPlus.length;
    const c = layer.wRef / span;
    const wEff = new Float64Array(n);
    if (readStd <= 0) {
      for (let k = 0; k < n; k++) wEff[k] = c * (layer.gChipPlus[k] - layer.gChipMinus[k]);
      return { wEff, meanCoeff: null, varCoeff: null };
    }
    const meanCoeff = new Float64Array(n);
    const varCoeff = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const gP = layer.gChipPlus[k];
      const gM = layer.gChipMinus[k];
      wEff[k] = c * (gP - gM);
      const [msP, varP, clipP] = clippedNormalMoments(gP, readStd, lo, hi);
      const [msM, varM, clipM] = clippedNormalMoments(gM, readStd, lo, hi);
      meanCoeff[k] = c * (msP - msM);
      varCoeff[k] = c * c * (varP + varM);
      expectedReadClippedCells += clipP + clipM;
    }
    return { wEff, meanCoeff, varCoeff };
  });
  return { model, chip, readStd, layers, expectedReadClippedCells };
}

function layerForward(
  session: ReadSession,
  layerIndex: number,
  input: Float64Array,
  inputSq: Float64Array | null,
  rng: Mulberry32 | null,
): { pre: Float64Array; relu: boolean } {
  const layer = session.chip.layers[layerIndex];
  const mom = session.layers[layerIndex];
  const inDim = layer.inDim;
  const outDim = layer.outDim;
  const pre = new Float64Array(outDim);
  const readStd = session.readStd;
  let meanShift: Float64Array | null = null;
  let stdOut: Float64Array | null = null;
  if (readStd > 0 && rng !== null && mom.meanCoeff !== null && mom.varCoeff !== null) {
    meanShift = new Float64Array(outDim);
    stdOut = new Float64Array(outDim);
    const vc = mom.varCoeff;
    const mc = mom.meanCoeff;
    const sq = inputSq ?? input;
    for (let j = 0; j < outDim; j++) {
      let base = layer.bias[j];
      let mean = 0;
      let variance = 0;
      const offset = j * inDim;
      for (let i = 0; i < inDim; i++) {
        const x = input[i];
        base += x * mom.wEff[offset + i];
        mean += x * mc[offset + i];
        variance += sq[i] * vc[offset + i];
      }
      pre[j] = base;
      meanShift[j] = mean;
      stdOut[j] = Math.sqrt(Math.max(variance, 0));
    }
    // Fresh preactivation noise for this layer, drawn in row-major order like Python.
    const z = rng.normalArray(outDim);
    for (let j = 0; j < outDim; j++) {
      pre[j] += meanShift[j] + z[j] * stdOut[j];
    }
  } else {
    for (let j = 0; j < outDim; j++) {
      let base = layer.bias[j];
      const offset = j * inDim;
      for (let i = 0; i < inDim; i++) {
        base += input[i] * mom.wEff[offset + i];
      }
      pre[j] = base;
    }
  }
  return { pre, relu: layerIndex === 0 };
}

function softmaxFromLogits(logits: Float64Array): number[] {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const ex = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    ex[i] = Math.exp(logits[i] - max);
    sum += ex[i];
  }
  return ex.map((v) => v / sum);
}

export function top2FromProbs(probs: ArrayLike<number>): {
  top1: number;
  top2: number;
  s1: number;
  s2: number;
  margin: number;
} {
  const idx = Array.from({ length: probs.length }, (_, i) => i);
  // Descending probability; ties resolved by the lower digit index.
  idx.sort((a, b) => probs[b] - probs[a] || a - b);
  const s1 = probs[idx[0]];
  const s2 = probs[idx[1]];
  return { top1: idx[0], top2: idx[1], s1, s2, margin: s1 - s2 };
}

/**
 * Run one fresh read. The RNG stream is consumed exactly like Python:
 * layer-1 preactivation normals first (128 values), then layer-2 normals (10).
 */
export function readSession(session: ReadSession, x: ArrayLike<number>, rng: Mulberry32): ReadResult {
  const layer0 = session.chip.layers[0];
  const in0 = new Float64Array(layer0.inDim);
  const in0Sq = new Float64Array(layer0.inDim);
  for (let i = 0; i < layer0.inDim; i++) {
    const v = x[i] ?? 0;
    in0[i] = v;
    in0Sq[i] = v * v;
  }
  const out1 = layerForward(session, 0, in0, in0Sq, rng);
  const hidden = new Float64Array(out1.pre.length);
  const hiddenSq = new Float64Array(out1.pre.length);
  for (let j = 0; j < hidden.length; j++) {
    const h = Math.max(0, out1.pre[j]);
    hidden[j] = h;
    hiddenSq[j] = h * h;
  }
  const out2 = layerForward(session, 1, hidden, hiddenSq, rng);
  const logits = Array.from(out2.pre);
  const probs = softmaxFromLogits(out2.pre);
  const top = top2FromProbs(probs);
  return { logits, probs, ...top };
}

/** Convenience wrapper for one-off Python-compatible reads. */
export function inferSingleShared(
  model: WebModel,
  chip: WebChip,
  x: ArrayLike<number>,
  readStd: number,
  rng: Mulberry32,
): ReadResult {
  return readSession(buildReadSession(model, chip, readStd), x, rng);
}

/** Plain float MLP forward (no memristor quantization) using exported rounded weights. */
export function plainFloatProbs(modelJson: ModelJson, x: ArrayLike<number>): number[] {
  const [fc1, fc2] = modelJson.layers;
  const h = new Float64Array(fc1.out_dim);
  for (let j = 0; j < fc1.out_dim; j++) {
    let sum = fc1.bias[j];
    const off = j * fc1.in_dim;
    for (let i = 0; i < fc1.in_dim; i++) sum += (x[i] ?? 0) * fc1.weights[off + i];
    h[j] = Math.max(0, sum);
  }
  const logits = new Float64Array(fc2.out_dim);
  for (let j = 0; j < fc2.out_dim; j++) {
    let sum = fc2.bias[j];
    const off = j * fc2.in_dim;
    for (let i = 0; i < fc2.in_dim; i++) sum += h[i] * fc2.weights[off + i];
    logits[j] = sum;
  }
  return softmaxFromLogits(logits);
}
