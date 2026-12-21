'use strict';
const { Rng } = require('./rng');
const { SoftmaxPolicy, discountedReturns } = require('./policy');
const { GaussianBandit } = require('./bandit');
const { Gridworld, valueIteration, evaluateGreedy } = require('./gridworld');
const { variance, tailMean, tailStd } = require('./metrics');

/** The three variants compared everywhere in this lab. */
const VARIANTS = [
  { name: 'vanilla', baseline: false, entropyBeta: 0 },
  { name: '+baseline', baseline: true, entropyBeta: 0 },
  { name: '+baseline+entropy', baseline: true, entropyBeta: 0.01 },
];

/**
 * Train REINFORCE on the bandit (single state, 1-step episodes, G = reward).
 * Records per-episode reward, advantage signal, and best-arm probability.
 */
function trainBandit({ variant = VARIANTS[1], episodes = 4000, alpha = 0.1,
  baselineAlpha = 0.05, seed = 42, bandit = new GaussianBandit() } = {}) {
  const rng = new Rng(seed);
  const policy = new SoftmaxPolicy({
    numStates: 1, numActions: bandit.numArms, alpha,
    baseline: variant.baseline, baselineAlpha, entropyBeta: variant.entropyBeta,
  });
  const rewards = []; const advantages = []; const gradients = [];
  for (let ep = 0; ep < episodes; ep++) {
    const arm = policy.sample(0, rng);
    const reward = bandit.pull(arm, rng);
    advantages.push(policy.update(0, arm, reward)); gradients.push(policy.lastGradient);
    rewards.push(reward);
  }
  const probs = policy.probs(0);
  return {
    variant: variant.name, policy, bandit, rewards,
    probs, bestArm: bandit.bestArm(), greedyArm: policy.greedyAction(0),
    probBest: probs[bandit.bestArm()],
    expectedReward: bandit.expectedReward(probs),
    optimalReward: bandit.bestMean(),
    tailRewardMean: tailMean(rewards, 500),
    advantageVariance: variance(advantages),
    gradientVariance: gradientVariance(gradients),
    entropy: policy.entropyAt(0),
  };
}

/**
 * Train REINFORCE on the gridworld (Monte Carlo returns, gamma discount).
 * Verifies the greedy policy against exact value iteration.
 */
function trainGridworld({ variant = VARIANTS[1], episodes = 6000, alpha = 0.15,
  baselineAlpha = 0.1, gamma = 0.99, seed = 42, env = new Gridworld() } = {}) {
  const rng = new Rng(seed);
  const policy = new SoftmaxPolicy({
    numStates: env.numStates, numActions: env.numActions, alpha,
    baseline: variant.baseline, baselineAlpha, entropyBeta: variant.entropyBeta,
  });
  const returns = []; const advantages = []; const gradients = []; let goals = 0;
  for (let ep = 0; ep < episodes; ep++) {
    let s = env.reset();
    const states = []; const actions = []; const rewards = [];
    let done = false;
    while (!done) {
      const a = policy.sample(s, rng);
      const out = env.step(a);
      states.push(s); actions.push(a); rewards.push(out.reward);
      s = out.state; done = out.done;
      if (out.reachedGoal) goals += 1;
    }
    const Gs = discountedReturns(rewards, gamma);
    const steps = states.map((state, t) => ({ state, action: actions[t], G: Gs[t] }));
    for (const st of steps) { advantages.push(policy.update(st.state, st.action, st.G)); gradients.push(policy.lastGradient); }
    returns.push(Gs[0]);
  }
  const optimal = valueIteration(env, gamma);
  const greedy = evaluateGreedy(env, (s) => policy.greedyAction(s), gamma);
  return {
    variant: variant.name, policy, env, returns,
    tailReturnMean: tailMean(returns, 500),
    tailReturnStd: tailStd(returns, 500),
    goalRate: goals / episodes,
    advantageVariance: variance(advantages),
    gradientVariance: gradientVariance(gradients),
    greedyReturn: greedy.ret, greedySteps: greedy.steps,
    greedyReachedGoal: greedy.reachedGoal,
    optimalReturn: optimal.optimalReturn,
    optimalityGap: optimal.optimalReturn - greedy.ret,
  };
}

/** Trace of gradient-estimator covariance: sum_j Var(g_j). */
function gradientVariance(grads) {
  if (!grads.length) return 0;
  return grads[0].reduce((acc, _, j) => acc + variance(grads.map((g) => g[j])), 0);
}

function compareBandit(opts = {}) {
  return VARIANTS.map((variant) => trainBandit({ ...opts, variant }));
}
function compareGridworld(opts = {}) {
  return VARIANTS.map((variant) => trainGridworld({ ...opts, variant }));
}

module.exports = { VARIANTS, trainBandit, trainGridworld, compareBandit, compareGridworld };
