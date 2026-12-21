'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { softmax, logSoftmax, entropy, gradLogProb, gradEntropy } = require('../src/softmax');
const { SoftmaxPolicy, discountedReturns } = require('../src/policy');
const { Rng } = require('../src/rng');

test('softmax is a distribution and shift-invariant', () => {
  const p = softmax([1, 2, 3]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.deepEqual(softmax([101, 102, 103]).map((x) => x.toFixed(10)),
    p.map((x) => x.toFixed(10)));
  assert.ok(p[2] > p[1] && p[1] > p[0]);
});

test('logSoftmax matches log(softmax); entropy bounds', () => {
  const logits = [0.3, -1, 2];
  logSoftmax(logits).forEach((lp, i) =>
    assert.ok(Math.abs(lp - Math.log(softmax(logits)[i])) < 1e-12));
  assert.ok(Math.abs(entropy([0.25, 0.25, 0.25, 0.25]) - Math.log(4)) < 1e-12);
  assert.equal(entropy([1, 0, 0]), 0);
});

test('gradLogProb and gradEntropy match finite differences', () => {
  const theta = [0.4, -0.2, 1.1]; const eps = 1e-6;
  const p = softmax(theta);
  gradLogProb(p, 2).forEach((g, j) => {
    const up = [...theta]; up[j] += eps;
    const dn = [...theta]; dn[j] -= eps;
    const fd = (logSoftmax(up)[2] - logSoftmax(dn)[2]) / (2 * eps);
    assert.ok(Math.abs(g - fd) < 1e-6, `gradLogProb[${j}]`);
  });
  gradEntropy(p).forEach((g, j) => {
    const up = [...theta]; up[j] += eps;
    const dn = [...theta]; dn[j] -= eps;
    const fd = (entropy(softmax(up)) - entropy(softmax(dn))) / (2 * eps);
    assert.ok(Math.abs(g - fd) < 1e-6, `gradEntropy[${j}]`);
  });
});

test('positive return raises taken action probability; negative lowers it', () => {
  const up = new SoftmaxPolicy({ numStates: 1, numActions: 3, alpha: 0.1 });
  const before = up.probs(0)[1];
  up.update(0, 1, 2);
  assert.ok(up.probs(0)[1] > before);
  const dn = new SoftmaxPolicy({ numStates: 1, numActions: 3, alpha: 0.1 });
  dn.update(0, 1, -2);
  assert.ok(dn.probs(0)[1] < before);
});

test('baseline centers the advantage and learns toward returns', () => {
  const pol = new SoftmaxPolicy({ numStates: 1, numActions: 2, baseline: true, baselineAlpha: 0.5 });
  assert.equal(pol.update(0, 0, 4), 4); // baseline starts at 0
  assert.equal(pol.values[0], 2);
  assert.equal(pol.update(0, 0, 4), 2); // advantage shrinks as V -> G
});

test('entropy bonus alone moves a peaked policy toward uniform', () => {
  const pol = new SoftmaxPolicy({ numStates: 1, numActions: 3, alpha: 0.5, entropyBeta: 1 });
  pol.theta[0] = [3, 0, 0];
  const h0 = pol.entropyAt(0);
  pol.update(0, 0, 0); // zero return, no baseline: only entropy gradient acts
  assert.ok(pol.entropyAt(0) > h0);
});

test('discountedReturns accumulates in reverse', () => {
  assert.deepEqual(discountedReturns([1, 1, 1], 0.5), [1.75, 1.5, 1]);
  assert.deepEqual(discountedReturns([], 0.99), []);
});

test('seeded RNG is deterministic; gaussian mean is sane', () => {
  const a = new Rng(7); const b = new Rng(7);
  assert.deepEqual([a.uniform(), a.uniform()], [b.uniform(), b.uniform()]);
  const rng = new Rng(1);
  const xs = Array.from({ length: 20000 }, () => rng.gaussian(2, 0.5));
  const m = xs.reduce((x, y) => x + y, 0) / xs.length;
  assert.ok(Math.abs(m - 2) < 0.03);
});
