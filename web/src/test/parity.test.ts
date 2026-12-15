import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

import { Mulberry32 } from '../lib/rng';
import {
  buildReadSession,
  buildWebModels,
  createWebChip,
  inferSingleShared,
  readSession,
} from '../lib/memristor';
import type {
  GaugeImagesFile,
  ModelsFile,
  ParityFixturesFile,
} from '../lib/types';

function readData<T>(name: string): T {
  const url = new URL(`../../public/data/${name}`, import.meta.url);
  return JSON.parse(readFileSync(url, 'utf-8')) as T;
}

const modelsFile = readData<ModelsFile>('models.json');
const imagesFile = readData<GaugeImagesFile>('gauge_images.json');
const fixtures = readData<ParityFixturesFile>('parity_fixtures.json');
const models = buildWebModels(modelsFile);
const images = new Map(imagesFile.images.map((image) => [image.image_id, image]));

describe('Test 8: web and Python produce matching results for the same input and seeds', () => {
  it('has exported fixtures and rounded models', () => {
    expect(fixtures.cases.length).toBeGreaterThanOrEqual(4);
    expect(modelsFile.models.baseline.layers.length).toBe(2);
    expect(modelsFile.spec.levels).toBe(64);
  });

  for (const testCase of fixtures.cases) {
    it(`matches Python for ${testCase.id} (${testCase.n_reads} fresh reads)`, () => {
      const image = images.get(testCase.image_id);
      expect(image).toBeDefined();
      if (!image) return;
      const x = image.pixels.map((pixel) => pixel / 255);
      const model = models[testCase.model];
      const chip = createWebChip(model, testCase.device_std_pct / 100, testCase.chip_seed);
      expect(chip.clippedCells).toBe(testCase.chip_device_clipped_cells);

      const session = buildReadSession(model, chip, testCase.read_std_pct / 100);
      const rng = new Mulberry32(testCase.read_seed);
      const tol = fixtures.tolerance;
      testCase.reads.forEach((expected, readIndex) => {
        const actual = readSession(session, x, rng);
        expect(actual.top1, `read ${readIndex} top1`).toBe(expected.top1);
        expect(actual.top2, `read ${readIndex} top2`).toBe(expected.top2);
        expect(Math.abs(actual.margin - expected.margin), `read ${readIndex} margin`).toBeLessThanOrEqual(tol.margin_abs);
        expect(actual.probs).toHaveLength(10);
        expect(actual.logits).toHaveLength(10);
        for (let k = 0; k < 10; k++) {
          expect(Math.abs(actual.probs[k] - expected.probs[k]), `read ${readIndex} prob ${k}`).toBeLessThanOrEqual(tol.probability_abs);
          expect(Math.abs(actual.logits[k] - expected.logits[k]), `read ${readIndex} logit ${k}`).toBeLessThanOrEqual(tol.logit_abs);
        }
        expect(actual.probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
      });
    });
  }

  it('keeps the chip fixed while fresh reads differ with read noise and match exactly at 0%', () => {
    const image = imagesFile.images[0];
    const x = image.pixels.map((pixel) => pixel / 255);
    const model = models.baseline;
    const chipA = createWebChip(model, 0.05, 111);
    const chipB = createWebChip(model, 0.05, 111);
    const chipC = createWebChip(model, 0.05, 222);
    expect(Array.from(chipA.layers[0].gChipPlus.slice(0, 8))).toEqual(Array.from(chipB.layers[0].gChipPlus.slice(0, 8)));
    expect(Array.from(chipA.layers[0].gChipPlus.slice(0, 8))).not.toEqual(Array.from(chipC.layers[0].gChipPlus.slice(0, 8)));

    const session = buildReadSession(model, chipA, 0.05);
    const rng = new Mulberry32(777);
    const r1 = readSession(session, x, rng);
    const r2 = readSession(session, x, rng);
    expect(r1.probs).not.toEqual(r2.probs);

    const zeroSession = buildReadSession(model, chipA, 0);
    const z1 = readSession(zeroSession, x, new Mulberry32(1));
    const z2 = readSession(zeroSession, x, new Mulberry32(2));
    expect(z1.probs).toEqual(z2.probs);
    expect(zeroSession.expectedReadClippedCells).toBe(0);

    const c1 = inferSingleShared(model, chipA, x, 0.05, new Mulberry32(9));
    const c2 = inferSingleShared(model, chipB, x, 0.05, new Mulberry32(9));
    expect(c1.probs).toEqual(c2.probs);
  });

  it('keeps all programmed and chip conductances in the physical range', () => {
    const model = models.baseline;
    for (const pct of [0, 1, 2, 5, 10, 20]) {
      const chip = createWebChip(model, pct / 100, 20261215 + pct);
      for (const layer of chip.layers) {
        for (const arr of [layer.gProgPlus, layer.gProgMinus, layer.gChipPlus, layer.gChipMinus]) {
          let min = Infinity;
          let max = -Infinity;
          for (let i = 0; i < arr.length; i++) {
            if (arr[i] < min) min = arr[i];
            if (arr[i] > max) max = arr[i];
          }
          expect(min).toBeGreaterThanOrEqual(modelsFile.spec.g_min_ms - 1e-12);
          expect(max).toBeLessThanOrEqual(modelsFile.spec.g_max_ms + 1e-12);
        }
      }
      if (pct === 0) expect(chip.clippedCells).toBe(0);
      if (pct === 20) expect(chip.clippedCells).toBeGreaterThan(0);
    }
  });
});
