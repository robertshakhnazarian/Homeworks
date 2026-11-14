"""
BONUS: evidence for the "better implementation plan" (see BONUS.md).

Re-uses the classes from ``Bandit.py`` (which is left untouched) and tests, over
many random seeds instead of one, whether the suggested improvements help:

1. slower epsilon decay than 1/t  (``1/sqrt(t)``),
2. a UCB1 baseline,
3. Thompson Sampling again as the reference.

Run:  python bonus_experiments.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys
from loguru import logger

from Bandit import (
    BANDIT_REWARDS,
    NUM_TRIALS,
    PLOT_DIR,
    BaseBandit,
    EpsilonGreedy,
    ThompsonSampling,
)

N_SEEDS = 30  # independent repetitions per algorithm


class EpsilonGreedySqrt(EpsilonGreedy):
    """Epsilon-Greedy with the slower decay ``epsilon_t = 1 / sqrt(t)``."""

    name = "EpsilonGreedy 1/sqrt(t)"

    @property
    def epsilon(self):
        """Current exploration rate ``1 / sqrt(t)``."""
        return 1.0 / np.sqrt(max(self.t, 1))


class UCB1(BaseBandit):
    """UCB1: play the arm with the largest ``mean + sqrt(2 ln t / n)``.

    Rewards are Gaussian here (not in [0, 1]), so the bonus is scaled by the
    known standard deviation.
    """

    name = "UCB1"

    def pull(self):
        """Play every arm once, then the arm with the highest upper bound."""
        untried = np.where(self.counts == 0)[0]
        if untried.size:
            arm = int(untried[0])
        else:
            bonus = self.std * np.sqrt(2.0 * np.log(self.t) / self.counts)
            arm = int(np.argmax(self.means + bonus))
        reward = self._sample_reward(arm)
        self.update(arm, reward)
        return arm, reward


class ThompsonWeakPrior(ThompsonSampling):
    """Thompson Sampling with a weak (wide) prior: ``N(0, 1/0.01)``, i.e. sd = 10.

    The homework prior ``N(0, 1)`` is too confident that unseen arms are near 0,
    so an arm that was never tried can stay unexplored. A wide prior fixes this.
    """

    name = "ThompsonSampling weak prior"

    def __init__(self, p, **kwargs):
        super().__init__(p, prior_mean=0.0, prior_precision=0.01, **kwargs)


ALGORITHMS = {
    "EpsilonGreedy 1/t (homework)": EpsilonGreedy,
    "EpsilonGreedy 1/sqrt(t)": EpsilonGreedySqrt,
    "UCB1": UCB1,
    "ThompsonSampling (prior N(0,1))": ThompsonSampling,
    "ThompsonSampling weak prior": ThompsonWeakPrior,
}


def run_many(cls, n_seeds=N_SEEDS):
    """Run ``cls`` for several seeds and return the cumulative-regret curves.

    Parameters
    ----------
    cls : type
        Bandit class to instantiate.
    n_seeds : int, optional
        Number of independent repetitions.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_seeds, NUM_TRIALS)``.
    """
    curves = []
    for seed in range(n_seeds):
        algo = cls(BANDIT_REWARDS, seed=seed).experiment(NUM_TRIALS)
        curves.append(algo.cumulative_regrets)
    return np.vstack(curves)


def main():
    """Run all algorithms over many seeds, log a table and save a plot."""
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level: <8} | {message}")
    results = {}
    for label, cls in ALGORITHMS.items():
        logger.info(f"{label}: {N_SEEDS} seeds x {NUM_TRIALS} trials")
        results[label] = run_many(cls)

    logger.info(f"Final cumulative regret (mean +/- std over {N_SEEDS} seeds)")
    for label, curves in results.items():
        final = curves[:, -1]
        logger.info(f"{label:<32} {final.mean():9.1f} +/- {final.std():8.1f}")

    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(1, NUM_TRIALS + 1)
    for label, curves in results.items():
        mean = curves.mean(axis=0)
        sd = curves.std(axis=0)
        ax.plot(x, mean, label=label)
        ax.fill_between(x, mean - sd, mean + sd, alpha=0.2)
    ax.set_xlabel("Trial")
    ax.set_ylabel("Cumulative regret")
    ax.set_title(f"Bonus: mean cumulative regret over {N_SEEDS} seeds (band = +/- 1 std)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "bonus_regret_comparison.png")
    fig.savefig(path, dpi=150)
    logger.info(f"Saved plot {path}")


if __name__ == "__main__":
    main()
