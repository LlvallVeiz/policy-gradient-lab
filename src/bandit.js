'use strict';
/**
 * Gaussian multi-armed bandit: pulling arm a yields N(means[a], std^2).
 * The known optimum is argmax(means) — used to verify learning.
 */
class GaussianBandit {
  constructor(means = [0.2, 0.5, 1.0, 0.4, 0.8], std = 1.0) {
    if (!Array.isArray(means) || means.length < 2) throw new Error('means needs >= 2 arms');
    this.means = [...means]; this.std = std;
  }
  get numArms() { return this.means.length; }
  pull(arm, rng) { return rng.gaussian(this.means[arm], this.std); }
  bestArm() { return this.means.indexOf(Math.max(...this.means)); }
  bestMean() { return Math.max(...this.means); }
  /** Expected reward of a stochastic policy: sum_a pi(a) * means[a]. */
  expectedReward(probs) {
    return probs.reduce((acc, p, a) => acc + p * this.means[a], 0);
  }
}
module.exports = { GaussianBandit };
