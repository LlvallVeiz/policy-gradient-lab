'use strict';
/** Numerically stable softmax and its calculus. */
function softmax(logits) {
  const m = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}
function logSoftmax(logits) {
  const m = Math.max(...logits);
  const logSum = m + Math.log(logits.reduce((a, z) => a + Math.exp(z - m), 0));
  return logits.map((z) => z - logSum);
}
/** Entropy H(pi) = -sum pi log pi (nats). */
function entropy(probs) {
  const h = -probs.reduce((a, p) => (p > 0 ? a + p * Math.log(p) : a), 0);
  return h === 0 ? 0 : h; // normalize -0
}
/** d log pi(a) / d theta_j = delta_{j,a} - pi_j. */
function gradLogProb(probs, action) {
  return probs.map((p, j) => (j === action ? 1 : 0) - p);
}
/** dH / d theta_j = -pi_j * (log pi_j + H). Derived in docs/DESIGN.md. */
function gradEntropy(probs) {
  const h = entropy(probs);
  return probs.map((p) => (p > 0 ? -p * (Math.log(p) + h) : 0));
}
module.exports = { softmax, logSoftmax, entropy, gradLogProb, gradEntropy };
