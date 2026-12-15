/**
 * 32-bit Mulberry32 PRNG with Box-Muller normal draws.
 * Mirrors python/memristor_ai/rng.py exactly so seeded browser inference can be
 * checked against Python fixtures. Not for cryptographic use.
 */
export class Mulberry32 {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  nextU32(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
    t = (t ^ ((t + (Math.imul(t ^ (t >>> 7), t | 61) >>> 0)) >>> 0)) >>> 0;
    t = (t ^ (t >>> 14)) >>> 0;
    return t >>> 0;
  }

  random(): number {
    return this.nextU32() / 4294967296;
  }

  normalArray(n: number): Float64Array {
    const out = new Float64Array(n);
    const twoPi = 2 * Math.PI;
    for (let i = 0; i < n; i += 2) {
      let u1 = this.random();
      const u2 = this.random();
      u1 = Math.max(u1, 1e-12);
      const radius = Math.sqrt(-2 * Math.log(u1));
      const angle = twoPi * u2;
      out[i] = radius * Math.cos(angle);
      if (i + 1 < n) out[i + 1] = radius * Math.sin(angle);
    }
    return out;
  }
}

/** Stable uint32 seed mixing for reproducible browser interactions. */
export function mixSeed(...parts: number[]): number {
  let h = 0x811c9dc5;
  for (const part of parts) {
    let x = Math.trunc(part) >>> 0;
    x = Math.imul(x ^ (x >>> 16), 0x7feb352d) >>> 0;
    x = Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 0;
    x = (x ^ (x >>> 16)) >>> 0;
    h = Math.imul(h ^ x, 0x01000193) >>> 0;
    h = (h ^ (h >>> 13)) >>> 0;
  }
  return h >>> 0;
}
