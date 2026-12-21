'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { GaussianBandit } = require('../src/bandit');
const { trainBandit, compareBandit, VARIANTS } = require('../src/train');

test('bandit optimum is the max-mean arm', () => {
  const b = new GaussianBandit([0.2, 0.5, 1.0, 0.4, 0.8]);
  assert.equal(b.bestArm(), 2);
  assert.equal(b.bestMean(), 1.0);
  assert.ok(Math.abs(b.expectedReward([0, 0, 1, 0, 0]) - 1.0) < 1e-12);
  assert.ok(Math.abs(b.expectedReward([0.2, 0.2, 0.2, 0.2, 0.2]) - 0.58) < 1e-12);
});

test('all variants identify the best arm (seed 42, demo settings)', () => {
  for (const r of compareBandit({ episodes: 2000, alpha: 0.05 })) {
    assert.equal(r.greedyArm, 2, r.variant);
    assert.ok(r.probBest > 0.85, `${r.variant} P(best)=${r.probBest}`);
    assert.ok(r.expectedReward > 0.96, r.variant);
  }
});

test('baseline reduces gradient-estimator variance vs vanilla', () => {
  const [vanilla, baseline] = compareBandit({ episodes: 2000, alpha: 0.05 });
  assert.ok(baseline.gradientVariance < vanilla.gradientVariance * 0.75,
    `${baseline.gradientVariance} vs ${vanilla.gradientVariance}`);
  assert.ok(baseline.probBest > vanilla.probBest);
});

test('entropy bonus keeps policy entropy higher than baseline-only', () => {
  const [, baseline, ent] = compareBandit({ episodes: 2000, alpha: 0.05 });
  assert.ok(ent.entropy > baseline.entropy);
  assert.equal(ent.greedyArm, 2);
});

test('longer training converges near the optimal expected reward', () => {
  const r = trainBandit({ variant: VARIANTS[1] }); // defaults: 4000 eps, alpha 0.1
  assert.ok(r.probBest > 0.98);
  assert.ok(r.optimalReward - r.expectedReward < 0.01);
});
