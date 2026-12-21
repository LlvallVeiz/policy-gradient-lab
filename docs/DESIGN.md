# Design

## Goal

Implement REINFORCE from scratch — no dependencies, Node stdlib only — in a
form where every claim can be checked against a known optimum. That drives
the two environments: a Gaussian bandit whose best arm is known by
construction, and a gridworld whose optimal return is computed exactly by
value iteration on the known model.

## Architecture

```
src/rng.js        mulberry32 seeded RNG + Box-Muller Gaussian
src/softmax.js    stable softmax / log-softmax, entropy, analytic gradients
src/policy.js     tabular softmax policy, baseline values, REINFORCE update
src/bandit.js     Gaussian multi-armed bandit + known optimum
src/gridworld.js  deterministic gridworld + value iteration + greedy eval
src/train.js      variant definitions, training loops, comparison harness
src/metrics.js    mean / variance / tail statistics
examples/demo.js  CLI comparison of the three variants (seed 42)
test/             node --test suites (21 tests)
```

The policy is tabular (`theta[state][action]`) on purpose: with no function
approximation, differences between variants come only from the estimator
(vanilla vs baseline vs entropy), not from representation or optimization
noise. The bandit is the single-state special case of the same policy class.

## The update

For a visited `(s, a)` with Monte Carlo return `G`:

```
theta[s] += alpha * (G - b(s)) * grad log pi(a|s)
          + alpha * beta * grad H(pi(.|s))
```

- `grad log pi(a|s)_j = delta_{j,a} - pi_j`
- `grad H(pi)_j = -pi_j * (log pi_j + H(pi))`, derived from
  `d pi_i / d theta_j = pi_i (delta_{ij} - pi_j)` and
  `H = -sum_i pi_i log pi_i`. Both gradients are checked against finite
  differences in `test/policy.test.js`.
- Baseline `b(s) = V[s]`, learned online by exponential averaging toward
  observed returns (`V[s] += baselineAlpha * (G - V[s])`). It is updated
  *after* computing the advantage, so the current return never leaks into
  its own baseline.
- Entropy coefficient `beta = 0.01` for the entropy variant, 0 otherwise.

## Measuring variance honestly

The headline comparison metric is the trace of the gradient estimator's
covariance, `sum_j Var(g_j)` over every update in training, where
`g = (G - b) * grad log pi(a|s)`. Pooled variance of the advantage alone
is *not* used as the headline: it mixes early/late training and ignores
the `grad log pi` weighting, and on the bandit it actually looks flat
while the true gradient variance drops ~40% with a baseline. Both numbers
are returned by the training functions so readers can see the difference.

## Determinism

All randomness flows from one seeded `Rng` per training run (default seed
42). Same seed ⇒ identical returns and identical final `theta`, asserted in
tests. Reported numbers in the README are copied from an actual demo run.

## Decisions and trade-offs

- **Monte Carlo returns, no bootstrapping.** Pure REINFORCE, matching
  Williams (1992); actor-critic/TD would change the estimator being studied.
- **Deterministic gridworld.** Stochastic transitions would make the
  "gap to optimum" a distribution; determinism keeps verification exact.
  Exploration difficulty still comes from the stochastic *policy*.
- **Step cost -0.04, gamma 0.99.** Makes the shortest path strictly
  optimal and the optimal return (0.7550) analytically reproducible:
  five discounted step costs plus a discounted +1 goal reward.
- **No npm dependencies.** `node --test` is the whole toolchain.
