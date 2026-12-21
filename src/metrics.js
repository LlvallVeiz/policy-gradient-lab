'use strict';
function mean(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0; }
function variance(xs) {
  if (!xs.length) return 0;
  const m = mean(xs);
  return xs.reduce((a, x) => a + (x - m) ** 2, 0) / xs.length;
}
function std(xs) { return Math.sqrt(variance(xs)); }
/** Mean of the last n values (or all if fewer). */
function tailMean(xs, n) { return mean(xs.slice(-n)); }
function tailStd(xs, n) { return std(xs.slice(-n)); }
module.exports = { mean, variance, std, tailMean, tailStd };
