# Research notes

## Primary sources

1. **Williams, R. J. (1992). "Simple Statistical Gradient-Following Algorithms
   for Connectionist Reinforcement Learning."** *Machine Learning* 8, 229–256.
   The original REINFORCE paper: the log-derivative trick
   `grad E[R] = E[R * grad log pi(a)]`, which this lab implements directly.
   https://link.springer.com/article/10.1007/BF00992696

2. **Sutton, R. S., McAllester, D., Singh, S., & Mansour, Y. (2000). "Policy
   Gradient Methods for Reinforcement Learning with Function Approximation."**
   *Advances in Neural Information Processing Systems 12 (NeurIPS 1999)*,
   1057–1063. Proves the policy gradient theorem and that subtracting a
   state-dependent baseline `b(s)` leaves the gradient unbiased while
   reducing its variance — the "+baseline" variant here.

3. **Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An
   Introduction* (2nd ed.).** MIT Press. Chapter 13 covers REINFORCE,
   REINFORCE with baseline, and the bandit/softmax-preference setting;
   Chapter 4 covers the value iteration used here as ground truth.
   http://incompleteideas.net/book/the-book-2nd.html

4. **Mnih, V., et al. (2016). "Asynchronous Methods for Deep Reinforcement
   Learning."** *ICML 2016*. Popularized adding an entropy bonus
   `beta * H(pi)` to the objective to discourage premature convergence —
   the "+baseline+entropy" variant here.
   https://arxiv.org/abs/1602.01783

5. **OpenAI Spinning Up — "Vanilla Policy Gradient."** A clear modern
   derivation of the same estimator, including the advantage form.
   https://spinningup.openai.com/en/latest/algorithms/vpg.html

## How the sources map to the code

| Concept | Source | Code |
|---|---|---|
| `theta += alpha * G * grad log pi(a\|s)` | Williams 1992 | `SoftmaxPolicy.update` |
| Baseline `b(s)`, unbiasedness | Sutton et al. 2000; S&B ch. 13 | `values[]`, `baselineAlpha` |
| Entropy bonus `beta * grad H(pi)` | Mnih et al. 2016 | `gradEntropy`, `entropyBeta` |
| Softmax preferences for bandits | S&B ch. 2 & 13 | `src/bandit.js`, `src/softmax.js` |
| Value iteration optimum | S&B ch. 4 | `valueIteration` in `src/gridworld.js` |

## Verified claims (seed 42, see README for full output)

- All three variants identify the bandit's best arm (arm 2, mean 1.0);
  the baseline reaches P(best) = 0.9338 vs 0.8863 vanilla after 2000 episodes.
- The baseline cuts gradient-estimator variance (trace of covariance)
  from 0.7134 to 0.4279 on the bandit and from 0.1067 to 0.0280 on the
  gridworld — the variance-reduction effect Sutton et al. predict.
- The entropy bonus (beta = 0.01) keeps bandit policy entropy higher
  (0.4243 vs 0.3077 nats) at a small cost in convergence speed here,
  because neither environment punishes early exploration much.
- Every variant's greedy gridworld policy matches the exact
  value-iteration optimum: discounted return 0.7550 in 6 steps, gap 0.
