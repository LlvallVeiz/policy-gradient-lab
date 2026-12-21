'use strict';
/** Deterministic seeded RNG (mulberry32) + Box-Muller Gaussian. No deps. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
class Rng {
  constructor(seed = 42) { this.next = mulberry32(seed); this.spare = null; }
  uniform() { return this.next(); }
  /** Sample index from a probability array. */
  choice(probs) {
    const r = this.next(); let acc = 0;
    for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (r < acc) return i; }
    return probs.length - 1;
  }
  gaussian(mean = 0, std = 1) {
    if (this.spare !== null) { const v = this.spare; this.spare = null; return mean + std * v; }
    let u = 0; let v = 0; let s = 0;
    do { u = this.next() * 2 - 1; v = this.next() * 2 - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
    const mul = Math.sqrt((-2 * Math.log(s)) / s);
    this.spare = v * mul;
    return mean + std * u * mul;
  }
}
module.exports = { Rng, mulberry32 };
