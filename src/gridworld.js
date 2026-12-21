'use strict';
/**
 * Deterministic gridworld, implemented from scratch.
 * 4x4 grid, start top-left, goal bottom-right (+1, terminal),
 * pit bottom-left (-1, terminal), two interior walls, step cost -0.04.
 * Bumping a wall / border leaves the agent in place (still costs a step).
 * Actions: 0=up, 1=right, 2=down, 3=left.
 *
 *   S . . .
 *   . # . .
 *   . . # .
 *   P . . G
 */
const ACTIONS = [[-1, 0], [0, 1], [1, 0], [0, -1]];

class Gridworld {
  constructor({ rows = 4, cols = 4, walls = [[1, 1], [2, 2]],
    start = [0, 0], goal = [3, 3], pit = [3, 0],
    stepReward = -0.04, goalReward = 1, pitReward = -1, maxSteps = 50 } = {}) {
    this.rows = rows; this.cols = cols;
    this.walls = new Set(walls.map(([r, c]) => r * cols + c));
    this.start = start[0] * cols + start[1];
    this.goal = goal[0] * cols + goal[1];
    this.pit = pit ? pit[0] * cols + pit[1] : -1;
    this.stepReward = stepReward; this.goalReward = goalReward;
    this.pitReward = pitReward; this.maxSteps = maxSteps;
    this.numStates = rows * cols; this.numActions = 4;
    this.reset();
  }
  reset() { this.state = this.start; this.steps = 0; return this.state; }
  isTerminal(s) { return s === this.goal || s === this.pit; }
  /** Pure transition model: {next, reward, done} for (s, a). */
  transition(s, a) {
    if (this.isTerminal(s)) return { next: s, reward: 0, done: true };
    const r = Math.floor(s / this.cols); const c = s % this.cols;
    const nr = r + ACTIONS[a][0]; const nc = c + ACTIONS[a][1];
    let next = s;
    if (nr >= 0 && nr < this.rows && nc >= 0 && nc < this.cols && !this.walls.has(nr * this.cols + nc)) {
      next = nr * this.cols + nc;
    }
    if (next === this.goal) return { next, reward: this.goalReward, done: true };
    if (next === this.pit) return { next, reward: this.pitReward, done: true };
    return { next, reward: this.stepReward, done: false };
  }
  step(a) {
    const { next, reward, done } = this.transition(this.state, a);
    this.state = next; this.steps += 1;
    const truncated = !done && this.steps >= this.maxSteps;
    return { state: next, reward, done: done || truncated, reachedGoal: next === this.goal };
  }
}

/**
 * Exact value iteration on the known model — the ground-truth optimum
 * the learned policy is verified against.
 */
function valueIteration(env, gamma = 0.99, tol = 1e-10, maxIter = 10000) {
  const V = new Array(env.numStates).fill(0);
  for (let iter = 0; iter < maxIter; iter++) {
    let delta = 0;
    for (let s = 0; s < env.numStates; s++) {
      if (env.isTerminal(s) || env.walls.has(s)) continue;
      let best = -Infinity;
      for (let a = 0; a < env.numActions; a++) {
        const { next, reward } = env.transition(s, a);
        best = Math.max(best, reward + gamma * V[next]);
      }
      delta = Math.max(delta, Math.abs(best - V[s]));
      V[s] = best;
    }
    if (delta < tol) break;
  }
  const policy = new Array(env.numStates).fill(0);
  const Q = Array.from({ length: env.numStates }, () => new Array(env.numActions).fill(0));
  for (let s = 0; s < env.numStates; s++) {
    for (let a = 0; a < env.numActions; a++) {
      const { next, reward } = env.transition(s, a);
      Q[s][a] = reward + gamma * V[next];
    }
    policy[s] = Q[s].indexOf(Math.max(...Q[s]));
  }
  return { V, Q, policy, optimalReturn: V[env.start] };
}

/** Deterministic discounted return of a greedy action function from start. */
function evaluateGreedy(env, actionFn, gamma = 0.99) {
  let s = env.reset(); let ret = 0; let discount = 1; let steps = 0; let reachedGoal = false;
  while (steps < env.maxSteps) {
    const out = env.step(actionFn(s));
    ret += discount * out.reward; discount *= gamma; steps += 1;
    reachedGoal = out.reachedGoal; s = out.state;
    if (out.done) break;
  }
  return { ret, steps, reachedGoal };
}

module.exports = { Gridworld, valueIteration, evaluateGreedy, ACTIONS };
