# HW2 – A/B Testing with Multi-Armed Bandits

Four ads with true mean rewards `[1, 2, 3, 4]`, 20,000 trials per algorithm, Gaussian rewards with known precision `tau = 1`.

## Run
```bash
pip install -r requirements.txt
python Bandit.py
```
Outputs: `EpsilonGreedy_rewards.csv`, `ThompsonSampling_rewards.csv`, `bandit_rewards.csv` (columns `Bandit, Reward, Algorithm`) and the figures in `plots/`.

## Design
- **Epsilon-Greedy**: `epsilon_t = 1/t` (explore with probability 1/t, otherwise pick the arm with the best empirical mean).
- **Thompson Sampling (known precision)**: Normal prior `N(0, 1/lambda0)` (`lambda0 = 1`) per arm; posterior precision `lambda0 + n*tau`, posterior mean `(lambda0*mu0 + tau*sum(x)) / (lambda0 + n*tau)`. Each trial samples every posterior and plays the argmax.
- **Regret**: pseudo-regret per trial = `best_mean - mean_of_chosen_arm`.

## Results (seed 42)
| Algorithm | Avg reward | Cumulative reward | Cumulative regret |
|---|---|---|---|
| Epsilon-Greedy | 3.695 | 73,907 | 6,181 |
| Thompson Sampling | 3.998 | 79,967 | 7 |

Epsilon-Greedy with `1/t` decay stops exploring too early: it can lock onto arm 3 (mean 3) for thousands of trials before arm 4 is found, which drives up its regret. Thompson Sampling keeps exploring in proportion to its uncertainty and converges to the best ad almost immediately.

## BONUS
See [BONUS.md](BONUS.md) for the improvement plan and `bonus_experiments.py` (run `python bonus_experiments.py`) for the 30-seed experiments that support it.
