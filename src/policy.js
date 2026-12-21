'use strict';
const { softmax, entropy, gradLogProb, gradEntropy } = require('./softmax');

/**
 * Tabular softmax policy: preferences theta[state][action],
 * pi(a|s) = softmax(theta[s])[a]. Optionally a learned state-value
 * baseline V[s] (exponential-average regression toward returns).
 *
 * REINFORCE update for one visited (s, a) with return G:
 *   theta[s] += alpha * (G - b(s)) * grad log pi(a|s)
 *             + alpha * beta * grad H(pi(.|s))     [entropy bonus]
 * where b(s) = V[s] if the baseline is enabled, else 0, and beta is
 * the entropy coefficient (0 disables the bonus).
 */
class SoftmaxPolicy {
  constructor({ numStates, numActions, alpha = 0.1, baseline = false,
    baselineAlpha = 0.1, entropyBeta = 0 } = {}) {
    if (!Number.isInteger(numStates) || numStates < 1) throw new Error('numStates must be a positive integer');
    if (!Number.isInteger(numActions) || numActions < 2) throw new Error('numActions must be an integer >= 2');
    this.numStates = numStates; this.numActions = numActions;
    this.alpha = alpha; this.useBaseline = baseline;
    this.baselineAlpha = baselineAlpha; this.entropyBeta = entropyBeta;
    this.theta = Array.from({ length: numStates }, () => new Array(numActions).fill(0));
    this.values = new Array(numStates).fill(0);
  }

  probs(state) { return softmax(this.theta[state]); }
  entropyAt(state) { return entropy(this.probs(state)); }
  greedyAction(state) {
    const row = this.theta[state];
    return row.indexOf(Math.max(...row));
  }
  sample(state, rng) { return rng.choice(this.probs(state)); }

  /**
   * One REINFORCE step. Returns the advantage (G - b) used, so callers
   * can measure gradient-signal variance across variants.
   */
  update(state, action, G) {
    const probs = this.probs(state);
    const b = this.useBaseline ? this.values[state] : 0;
    const advantage = G - b;
    const gLog = gradLogProb(probs, action);
    this.lastGradient = gLog.map((g) => advantage * g);
    const gEnt = this.entropyBeta > 0 ? gradEntropy(probs) : null;
    for (let j = 0; j < this.numActions; j++) {
      let delta = advantage * gLog[j];
      if (gEnt) delta += this.entropyBeta * gEnt[j];
      this.theta[state][j] += this.alpha * delta;
    }
    if (this.useBaseline) {
      this.values[state] += this.baselineAlpha * (G - this.values[state]);
    }
    return advantage;
  }

  /** Apply REINFORCE to a whole episode: [{state, action, G}, ...]. */
  updateEpisode(steps) {
    return steps.map(({ state, action, G }) => this.update(state, action, G));
  }
}

/** Discounted returns G_t for a reward list (reverse accumulation). */
function discountedReturns(rewards, gamma = 0.99) {
  const out = new Array(rewards.length);
  let g = 0;
  for (let t = rewards.length - 1; t >= 0; t--) { g = rewards[t] + gamma * g; out[t] = g; }
  return out;
}

module.exports = { SoftmaxPolicy, discountedReturns };
