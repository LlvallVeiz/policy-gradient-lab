# Policy Gradient Lab — REINFORCE from Scratch

A dependency-free JavaScript implementation of the REINFORCE policy-gradient
algorithm (Williams, 1992) with a tabular softmax policy, comparing three
variants — **vanilla**, **+baseline**, and **+baseline+entropy** — on two
environments whose optima are known exactly, so learning is verified, not
just eyeballed.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Summary

- **Softmax policy** `pi(a|s) = softmax(theta[s])`, preferences learned by
  gradient ascent on expected return.
- **Environments from scratch:** a 5-arm Gaussian bandit (best arm known by
  construction) and a 4×4 gridworld with walls, a pit, and a goal (optimal
  return computed exactly by value iteration).
- **Headline result (seed 42):** every variant identifies the bandit's best
  arm and learns a greedy gridworld policy whose discounted return exactly
  matches the value-iteration optimum (0.7550, 6 steps, gap 0.0000). The
  baseline cuts gradient-estimator variance by ~40% on the bandit and ~74%
  on the gridworld; the entropy bonus preserves exploration at a small
  convergence-speed cost in these forgiving environments.

## Background / theory

REINFORCE estimates the policy gradient with the log-derivative trick:

```
grad J(theta) = E[ G_t * grad log pi(a_t | s_t) ]
theta        += alpha * G_t * grad log pi(a_t | s_t)
```

where `G_t` is the Monte Carlo discounted return. Two classic refinements:

- **Baseline:** subtract a state-dependent `b(s) ≈ V(s)`. Since
  `E[b(s) * grad log pi(a|s)] = 0`, this leaves the gradient unbiased
  (Sutton et al., 2000) while reducing its variance. Here `V[s]` is learned
  online by exponential averaging toward observed returns, and the update
  uses the advantage `G_t - V[s]`.
- **Entropy bonus:** add `beta * H(pi(.|s))` to the objective to discourage
  premature collapse to a deterministic policy (as in A3C, Mnih et al.,
  2016). Its gradient w.r.t. preferences is
  `dH/d theta_j = -pi_j * (log pi_j + H(pi))`, verified against finite
  differences in the tests.

For the softmax policy, `grad log pi(a|s)_j = delta_{j,a} - pi_j`, so a
positive advantage pushes the taken action's preference up and all others
down in proportion to their current probability.

Full citations and how each source maps to code: [docs/RESEARCH.md](docs/RESEARCH.md).
Architecture and design rationale: [docs/DESIGN.md](docs/DESIGN.md).

## Project structure

```
src/rng.js        seeded RNG (mulberry32) + Box-Muller Gaussian
src/softmax.js    stable softmax, log-softmax, entropy, analytic gradients
src/policy.js     tabular softmax policy + REINFORCE update + returns
src/bandit.js     Gaussian multi-armed bandit with known optimum
src/gridworld.js  4x4 gridworld, value iteration, greedy evaluation
src/train.js      three variants + training/comparison harness
src/metrics.js    mean / variance / tail statistics
examples/demo.js  CLI: vanilla vs +baseline vs +baseline+entropy
test/             node --test suites (policy, bandit, gridworld, train)
docs/             RESEARCH.md, DESIGN.md
```

## How to run

Requires Node.js >= 18 (developed on Node 24). No dependencies to install.

```bash
node examples/demo.js   # or: npm run demo
node --test             # or: npm test
```

## Example output

Real output of `node examples/demo.js` (seed 42, deterministic):

```
=== REINFORCE lab (seed 42) ===

--- Gaussian bandit: means [0.2, 0.5, 1.0, 0.4, 0.8], std 1, 2000 episodes, alpha 0.05 ---
known optimum: arm 2, expected reward 1.0000
vanilla            greedyArm=2 P(best)=0.8863 E[reward]=0.9675 last500=0.9137 gradVar=0.7134 entropy=0.4390
+baseline          greedyArm=2 P(best)=0.9338 E[reward]=0.9782 last500=0.9185 gradVar=0.4279 entropy=0.3077
+baseline+entropy  greedyArm=2 P(best)=0.8980 E[reward]=0.9672 last500=0.9151 gradVar=0.4653 entropy=0.4243

--- Gridworld 4x4 (goal +1, pit -1, step -0.04), 2000 episodes, alpha 0.15, gamma 0.99 ---
known optimum (value iteration): discounted return 0.7550
vanilla            greedyReturn=0.7550 gap=0.0000 greedySteps=6 goal=true last500=0.7413 +/- 0.0316 goalRate=0.996 gradVar=0.1067
+baseline          greedyReturn=0.7550 gap=0.0000 greedySteps=6 goal=true last500=0.7395 +/- 0.0366 goalRate=0.992 gradVar=0.0280
+baseline+entropy  greedyReturn=0.7550 gap=0.0000 greedySteps=6 goal=true last500=0.7301 +/- 0.0463 goalRate=0.987 gradVar=0.0289
```

Reading it: `gradVar` is the trace of the gradient estimator's covariance
over training — the quantity a baseline is supposed to shrink, and it does
(0.7134 → 0.4279 bandit; 0.1067 → 0.0280 gridworld). The entropy variant
keeps bandit policy entropy at 0.4243 nats vs 0.3077 for baseline-only.
Tests: **21 passing** (`node --test`), covering gradient correctness
(finite differences), best-arm identification, exact optimality of the
learned greedy policy, variance reduction, determinism, and robustness
across seeds.

## Design decisions

- **Tabular policy, no function approximation** — isolates the estimator
  (vanilla vs baseline vs entropy) as the only moving part.
- **Known optima as ground truth** — bandit best arm by construction;
  gridworld optimum by exact value iteration on the known model.
- **Pure Monte Carlo REINFORCE** — no bootstrapping/TD, matching the
  original algorithm; the baseline is a learned return average, not a critic.
- **Gradient variance measured correctly** — trace of covariance of
  `(G - b) * grad log pi`, not pooled advantage variance (see DESIGN.md).
- **Seeded everything** — one mulberry32 RNG per run; identical seed gives
  identical returns and final preferences, so every number above reproduces.

## Limitations

- Tabular policies don't scale beyond small discrete state spaces; no
  neural-network function approximation, continuous actions, or
  actor-critic bootstrapping (A2C/PPO territory).
- The gridworld is deterministic and small; stochastic transitions or
  sparse rewards would make REINFORCE's variance problem much harsher.
- The baseline is a per-state exponential average, not the variance-optimal
  baseline, and shares the episode's returns (updated after each step's
  advantage is computed, so there's no self-leakage).
- Single-seed headline numbers (seed 42) for reproducibility; the test
  suite additionally checks greedy-goal success across seeds 1, 7, and 123,
  but this is a teaching lab, not a statistical benchmark.

## Skills demonstrated

Reinforcement learning (policy gradients, REINFORCE, baselines, entropy
regularization), dynamic programming (value iteration), probability
(softmax, entropy, Gaussian sampling), numerical stability, variance
analysis, deterministic seeded experimentation, and test-driven
verification against known optima — in dependency-free JavaScript
(Node.js stdlib, `node --test`).

## License

MIT — see [LICENSE](LICENSE).
