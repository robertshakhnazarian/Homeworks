# BONUS – Better Implementation Plan

The main homework (`Bandit.py`) is kept exactly as specified. This file proposes improvements, and `bonus_experiments.py` tests them (30 random seeds × 20,000 trials; run `python bonus_experiments.py`).

## 1. The evaluation itself should be better
The homework runs each algorithm **once**. That is risky: with seed 42 Thompson Sampling got a regret of 7, but across 30 seeds its average was 342 with a large spread. A single run can make an algorithm look much better or worse than it is.

**Plan:** repeat every experiment over many seeds and report mean ± std (or confidence bands).

## 2. Results over 30 seeds (final cumulative regret, lower is better)

| Algorithm | Mean regret | Std |
|---|---|---|
| Epsilon-Greedy, `1/t` (homework) | 1039.2 | 3642.3 |
| Epsilon-Greedy, `1/sqrt(t)` | 430.0 | 38.2 |
| UCB1 | 36.7 | 9.6 |
| Thompson Sampling, prior `N(0, 1)` (homework) | 342.2 | 583.3 |
| **Thompson Sampling, weak prior `N(0, 10²)`** | **32.1** | **8.3** |

Plot: `plots/bonus_regret_comparison.png`.

## 3. Concrete improvements

1. **Epsilon-Greedy: decay more slowly.** `1/t` shrinks so fast that the algorithm sometimes never tries the best ad and gets stuck: in some seeds one ad was almost never pulled and regret exploded (std 3642). Using `1/sqrt(t)` made regret about 2.4× lower and far more stable (std 38).
2. **Thompson Sampling: use a weaker prior.** The `N(0, 1)` prior is too confident that untested ads are near 0, while the true rewards are 1–4, so a good ad can stay unexplored. A wide prior (precision 0.01) cut mean regret from 342 to 32 (about 10× lower) and removed the unlucky runs.
3. **Add UCB1 as a baseline.** It performs almost as well as the best Thompson Sampling and has no prior to tune.
4. **Choose hyper-parameters on data**, not by hand: tune epsilon schedule and prior precision on a grid over several seeds.

## 4. Ideas for a real A/B test (not implemented)
- **Binary rewards:** real ads are click / no-click, so use Beta–Bernoulli Thompson Sampling instead of Gaussian rewards.
- **Unknown variance:** use a Normal-Gamma posterior instead of a known precision.
- **Non-stationarity:** ad performance drifts, so use discounted or sliding-window estimates.
- **Context:** use contextual bandits (LinUCB or contextual Thompson Sampling) to pick the ad per user.
- **Delayed / batched feedback:** update posteriors in batches, since clicks arrive late.
- **Stopping rule:** stop the test once the posterior probability that one ad is best passes a threshold, instead of always running 20,000 trials.
