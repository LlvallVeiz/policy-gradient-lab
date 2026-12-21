'use strict';
/** CLI demo: vanilla vs +baseline vs +baseline+entropy, seeded (42). */
const { compareBandit, compareGridworld } = require('../src/train');

const f = (x, d = 4) => (Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d);

console.log('=== REINFORCE lab (seed 42) ===\n');

console.log('--- Gaussian bandit: means [0.2, 0.5, 1.0, 0.4, 0.8], std 1, 2000 episodes, alpha 0.05 ---');
console.log('known optimum: arm 2, expected reward 1.0000');
for (const r of compareBandit({ episodes: 2000, alpha: 0.05 })) {
  console.log(
    `${r.variant.padEnd(18)} greedyArm=${r.greedyArm} P(best)=${f(r.probBest)} ` +
    `E[reward]=${f(r.expectedReward)} last500=${f(r.tailRewardMean)} ` +
    `gradVar=${f(r.gradientVariance)} entropy=${f(r.entropy)}`);
}

console.log('\n--- Gridworld 4x4 (goal +1, pit -1, step -0.04), 2000 episodes, alpha 0.15, gamma 0.99 ---');
const grid = compareGridworld({ episodes: 2000, alpha: 0.15 });
console.log(`known optimum (value iteration): discounted return ${f(grid[0].optimalReturn)}`);
for (const r of grid) {
  console.log(
    `${r.variant.padEnd(18)} greedyReturn=${f(r.greedyReturn)} gap=${f(r.optimalityGap)} ` +
    `greedySteps=${r.greedySteps} goal=${r.greedyReachedGoal} ` +
    `last500=${f(r.tailReturnMean)} +/- ${f(r.tailReturnStd)} goalRate=${f(r.goalRate, 3)} ` +
    `gradVar=${f(r.gradientVariance)}`);
}
