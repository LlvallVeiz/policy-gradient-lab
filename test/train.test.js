'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { trainGridworld, compareGridworld, VARIANTS } = require('../src/train');

test('all variants learn a greedy policy matching the value-iteration optimum', () => {
  for (const r of compareGridworld({ episodes: 2000, alpha: 0.15 })) {
    assert.equal(r.greedyReachedGoal, true, r.variant);
    assert.equal(r.greedySteps, 6, r.variant);
    assert.ok(Math.abs(r.optimalityGap) < 1e-9,
      `${r.variant} gap=${r.optimalityGap}`);
    assert.ok(r.tailReturnMean > 0.70, `${r.variant} tail=${r.tailReturnMean}`);
  }
});

test('baseline cuts gridworld gradient variance by more than half', () => {
  const [vanilla, baseline, ent] = compareGridworld({ episodes: 2000, alpha: 0.15 });
  assert.ok(baseline.gradientVariance < vanilla.gradientVariance * 0.5,
    `${baseline.gradientVariance} vs ${vanilla.gradientVariance}`);
  assert.ok(ent.gradientVariance < vanilla.gradientVariance * 0.5);
});

test('training is deterministic for a fixed seed', () => {
  const a = trainGridworld({ variant: VARIANTS[1], episodes: 500 });
  const b = trainGridworld({ variant: VARIANTS[1], episodes: 500 });
  assert.deepEqual(a.returns, b.returns);
  assert.deepEqual(a.policy.theta, b.policy.theta);
});

test('different seeds still reach the goal greedily (robustness)', () => {
  for (const seed of [1, 7, 123]) {
    const r = trainGridworld({ variant: VARIANTS[1], episodes: 3000, seed });
    assert.equal(r.greedyReachedGoal, true, `seed ${seed}`);
    assert.ok(r.optimalityGap < 0.05, `seed ${seed} gap=${r.optimalityGap}`);
  }
});
