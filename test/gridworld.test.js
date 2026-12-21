'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { Gridworld, valueIteration, evaluateGreedy } = require('../src/gridworld');

test('transitions: move, wall bump, border bump, goal, pit', () => {
  const env = new Gridworld();
  assert.deepEqual(env.transition(0, 1), { next: 1, reward: -0.04, done: false }); // right
  assert.equal(env.transition(1, 2).next, 1); // down into wall (1,1): stay
  assert.equal(env.transition(0, 0).next, 0); // up off grid: stay
  assert.deepEqual(env.transition(14, 1), { next: 15, reward: 1, done: true }); // goal
  assert.deepEqual(env.transition(8, 2), { next: 12, reward: -1, done: true }); // pit
  assert.equal(env.transition(15, 0).done, true); // terminal absorbs
});

test('value iteration finds the known optimum: 6-step path, return ~0.755', () => {
  const env = new Gridworld();
  const { V, policy, optimalReturn } = valueIteration(env, 0.99);
  // Shortest safe path is 6 steps: five -0.04 steps then +1, discounted.
  const expected = [0, 1, 2, 3, 4].reduce((a, t) => a - 0.04 * 0.99 ** t, 0) + 0.99 ** 5;
  assert.ok(Math.abs(optimalReturn - expected) < 1e-9);
  assert.ok(Math.abs(optimalReturn - 0.7550) < 1e-3);
  const greedy = evaluateGreedy(env, (s) => policy[s], 0.99);
  assert.equal(greedy.steps, 6);
  assert.equal(greedy.reachedGoal, true);
  assert.ok(Math.abs(greedy.ret - V[env.start]) < 1e-9);
});

test('value iteration: states nearer the goal are worth more; pit is avoided', () => {
  const env = new Gridworld();
  const { V, policy } = valueIteration(env, 0.99);
  assert.ok(V[14] > V[13] && V[13] > V[0]); // approaching goal along bottom row
  assert.notEqual(policy[8], 2); // above the pit: optimal action is not down
  assert.equal(policy[8], 1); // ... it is right, toward the goal
});

test('episode truncates at maxSteps', () => {
  const env = new Gridworld({ maxSteps: 3 });
  env.reset();
  let out;
  for (let i = 0; i < 3; i++) out = env.step(0); // bump top wall forever
  assert.equal(out.done, true);
  assert.equal(out.reachedGoal, false);
});
