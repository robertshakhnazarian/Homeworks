"""
A/B testing with multi-armed bandits: Epsilon-Greedy vs. Thompson Sampling.

Scenario
--------
Four advertisement options (bandits) have true mean rewards ``[1, 2, 3, 4]``.
Every pull returns a Gaussian reward with that mean and a known precision
(``tau = 1``, i.e. unit variance). Each algorithm plays ``20000`` trials.

Run this file to execute the full experiment, write the CSV files, create the
plots and log the summary (cumulative reward / regret).

    python Bandit.py
"""
############################### LOGGER
import os
import sys
from abc import ABC, abstractmethod

import matplotlib

matplotlib.use("Agg")  # headless backend: plots are saved to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

############################### CONFIGURATION
BANDIT_REWARDS = [1, 2, 3, 4]  # true mean reward of each advertisement
NUM_TRIALS = 20000  # number of trials per algorithm
PRECISION = 1.0  # known precision (1 / variance) of the reward noise
SEED = 42  # reproducibility

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

# logger: INFO and above on stderr (debug is kept for the log file)
logger.remove()
logger.add(sys.stderr, level="DEBUG", format="{time:HH:mm:ss} | {level: <8} | {message}")


class Bandit(ABC):
    ##==== DO NOT REMOVE ANYTHING FROM THIS CLASS ====##

    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):
        # store data in csv
        # print average reward (use f strings to make it informative)
        # print average regret (use f strings to make it informative)
        pass


#--------------------------------------#


class BaseBandit(Bandit):
    """Shared machinery for the two algorithms.

    The object represents the whole 4-armed problem: it holds the true arm
    means, the per-arm statistics, and the history of the experiment.
    Subclasses only implement how an arm is *chosen* (:meth:`pull`) and how
    the beliefs are *updated* (:meth:`update`).

    Parameters
    ----------
    p : list of float
        True mean reward of every arm (bandit).
    precision : float, optional
        Known precision (1 / variance) of the reward noise.
    seed : int, optional
        Seed of the random number generator.
    """

    name = "Base"

    def __init__(self, p, precision=PRECISION, seed=SEED):
        self.p = np.asarray(p, dtype=float)
        self.n_arms = len(self.p)
        self.precision = float(precision)
        self.std = 1.0 / np.sqrt(self.precision)
        self.rng = np.random.default_rng(seed)
        self.best_mean = self.p.max()

        self.counts = np.zeros(self.n_arms, dtype=int)  # pulls per arm
        self.means = np.zeros(self.n_arms)  # empirical mean per arm
        self.t = 0  # trials played so far

        # history
        self.arms = []  # chosen arm each trial
        self.rewards = []  # observed reward each trial
        self.regrets = []  # pseudo-regret each trial: best_mean - p[arm]

    def __repr__(self):
        """Readable description of the algorithm and its arms."""
        return f"{self.name}(arms={self.p.tolist()}, precision={self.precision})"

    def _sample_reward(self, arm):
        """Draw a Gaussian reward for ``arm`` (known precision)."""
        return self.rng.normal(self.p[arm], self.std)

    @abstractmethod
    def pull(self):
        """Choose an arm, observe its reward and return ``(arm, reward)``."""

    def update(self, arm, reward):
        """Update the running statistics and the history after a pull.

        Parameters
        ----------
        arm : int
            Index of the pulled arm.
        reward : float
            Observed reward.
        """
        self.counts[arm] += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]
        self.arms.append(arm)
        self.rewards.append(reward)
        self.regrets.append(self.best_mean - self.p[arm])

    def experiment(self, n_trials=NUM_TRIALS):
        """Run the experiment for ``n_trials`` trials.

        Parameters
        ----------
        n_trials : int, optional
            Number of trials.
        """
        logger.info(f"Running {self.name} for {n_trials} trials")
        for _ in range(n_trials):
            self.t += 1
            self.pull()
        logger.debug(f"{self.name}: pulls per arm = {self.counts.tolist()}")
        return self

    # ------------------------------------------------------------------ #
    @property
    def cumulative_rewards(self):
        """Cumulative reward after every trial."""
        return np.cumsum(self.rewards)

    @property
    def cumulative_regrets(self):
        """Cumulative (pseudo-)regret after every trial."""
        return np.cumsum(self.regrets)

    def report(self, path=None):
        """Store the data in a CSV and log the summary.

        The CSV has the columns ``Bandit, Reward, Algorithm`` (one row per
        trial). The average and cumulative reward / regret are logged.

        Parameters
        ----------
        path : str, optional
            Output CSV path. Defaults to ``<name>_rewards.csv`` next to this file.
        """
        path = path or os.path.join(OUTPUT_DIR, f"{self.name}_rewards.csv")
        df = pd.DataFrame(
            {
                "Bandit": self.arms,
                "Reward": self.rewards,
                "Algorithm": self.name,
            }
        )
        df.to_csv(path, index=False)
        logger.info(f"{self.name}: saved {len(df)} rows to {path}")

        n = len(self.rewards)
        logger.info(f"{self.name}: average reward = {np.mean(self.rewards):.4f}")
        logger.info(f"{self.name}: average regret = {np.mean(self.regrets):.4f}")
        logger.info(f"{self.name}: cumulative reward = {self.cumulative_rewards[-1]:.2f}")
        logger.info(f"{self.name}: cumulative regret = {self.cumulative_regrets[-1]:.2f}")
        logger.info(
            f"{self.name}: share of pulls on the best arm = "
            f"{self.counts[int(np.argmax(self.p))] / n:.2%}"
        )
        return df


#--------------------------------------#


class Visualization():
    """Plots for one or two finished experiments."""

    @staticmethod
    def _save(fig, filename):
        """Save a figure into the plots directory and close it."""
        os.makedirs(PLOT_DIR, exist_ok=True)
        path = os.path.join(PLOT_DIR, filename)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info(f"Saved plot {path}")

    def plot1(self, bandit):
        """Visualize the learning process of one algorithm (linear and log).

        Shows the running average reward per trial against the optimal mean, on a
        linear and a logarithmic x-axis, plus the estimated mean of every arm.

        Parameters
        ----------
        bandit : BaseBandit
            A finished experiment.
        """
        rewards = np.asarray(bandit.rewards)
        trials = np.arange(1, len(rewards) + 1)
        running_avg = np.cumsum(rewards) / trials

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for ax, scale in zip(axes, ["linear", "log"]):
            ax.plot(trials, running_avg, label="Average reward")
            ax.axhline(bandit.best_mean, color="red", ls="--", label="Optimal mean")
            ax.set_xscale(scale)
            ax.set_xlabel(f"Trial ({scale} scale)")
            ax.set_ylabel("Average reward")
            ax.set_title(f"{bandit.name}: learning process ({scale})")
            ax.legend()
            ax.grid(alpha=0.3)
        self._save(fig, f"plot1_{bandit.name}.png")

        # estimated mean of every arm over time
        arms = np.asarray(bandit.arms)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for k in range(bandit.n_arms):
            mask = arms == k
            idx = np.where(mask)[0]
            if idx.size == 0:
                continue
            est = np.cumsum(rewards[mask]) / np.arange(1, idx.size + 1)
            ax.plot(idx + 1, est, label=f"Arm {k} (true {bandit.p[k]:g})")
            ax.axhline(bandit.p[k], color="grey", ls=":", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("Trial (log scale)")
        ax.set_ylabel("Estimated mean reward")
        ax.set_title(f"{bandit.name}: estimated mean per arm")
        ax.legend()
        ax.grid(alpha=0.3)
        self._save(fig, f"plot1_{bandit.name}_arm_estimates.png")

    def plot2(self, eg, ts):
        """Compare Epsilon-Greedy and Thompson Sampling.

        Left: cumulative rewards. Right: cumulative regrets.

        Parameters
        ----------
        eg : BaseBandit
            Finished Epsilon-Greedy experiment.
        ts : BaseBandit
            Finished Thompson Sampling experiment.
        """
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for algo in (eg, ts):
            axes[0].plot(algo.cumulative_rewards, label=algo.name)
            axes[1].plot(algo.cumulative_regrets, label=algo.name)
        axes[0].set_title("Cumulative reward")
        axes[1].set_title("Cumulative regret")
        for ax in axes:
            ax.set_xlabel("Trial")
            ax.legend()
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Cumulative reward")
        axes[1].set_ylabel("Cumulative regret")
        self._save(fig, "plot2_cumulative_comparison.png")


#--------------------------------------#


class EpsilonGreedy(BaseBandit):
    """Epsilon-Greedy with epsilon decaying as ``1 / t``.

    At trial ``t`` a random arm is explored with probability ``1 / t``;
    otherwise the arm with the highest empirical mean is exploited.
    """

    name = "EpsilonGreedy"

    def __init__(self, p, precision=PRECISION, seed=SEED):
        super().__init__(p, precision, seed)

    @property
    def epsilon(self):
        """Current exploration rate ``1 / t``."""
        return 1.0 / max(self.t, 1)

    def pull(self):
        """Pick an arm with epsilon-greedy, observe the reward and update."""
        if self.rng.random() < self.epsilon:
            arm = int(self.rng.integers(self.n_arms))  # explore
        else:
            arm = int(np.argmax(self.means))  # exploit
        reward = self._sample_reward(arm)
        self.update(arm, reward)
        return arm, reward


#--------------------------------------#


class ThompsonSampling(BaseBandit):
    """Thompson Sampling for Gaussian rewards with known precision.

    Each arm has a Normal posterior over its mean. With a Normal prior
    ``N(mu0, 1 / lambda0)`` and known reward precision ``tau``::

        lambda_n = lambda0 + n * tau
        mu_n     = (lambda0 * mu0 + tau * sum(rewards)) / lambda_n

    An arm is chosen by sampling every posterior and taking the largest sample.

    Parameters
    ----------
    p : list of float
        True mean reward of every arm.
    precision : float, optional
        Known precision of the reward noise.
    prior_mean : float, optional
        Prior mean ``mu0``.
    prior_precision : float, optional
        Prior precision ``lambda0``.
    """

    name = "ThompsonSampling"

    def __init__(self, p, precision=PRECISION, seed=SEED, prior_mean=0.0, prior_precision=1.0):
        super().__init__(p, precision, seed)
        self.post_mean = np.full(self.n_arms, float(prior_mean))
        self.post_precision = np.full(self.n_arms, float(prior_precision))
        self.prior_mean = float(prior_mean)
        self.prior_precision = float(prior_precision)
        self.sums = np.zeros(self.n_arms)

    def pull(self):
        """Sample every posterior, play the best sample, observe and update."""
        samples = self.rng.normal(self.post_mean, 1.0 / np.sqrt(self.post_precision))
        arm = int(np.argmax(samples))
        reward = self._sample_reward(arm)
        self.update(arm, reward)
        return arm, reward

    def update(self, arm, reward):
        """Update the posterior of the pulled arm, then the shared history."""
        self.sums[arm] += reward
        n = self.counts[arm] + 1
        self.post_precision[arm] = self.prior_precision + n * self.precision
        self.post_mean[arm] = (
            self.prior_precision * self.prior_mean + self.precision * self.sums[arm]
        ) / self.post_precision[arm]
        super().update(arm, reward)


#--------------------------------------#


def comparison(eg, ts):
    """Compare the two algorithms visually and numerically.

    Creates the cumulative reward/regret comparison and logs which algorithm
    wins on each metric.

    Parameters
    ----------
    eg : EpsilonGreedy
        Finished Epsilon-Greedy experiment.
    ts : ThompsonSampling
        Finished Thompson Sampling experiment.
    """
    viz = Visualization()
    viz.plot2(eg, ts)

    # extra visual: share of pulls going to the best arm in a moving window
    best = int(np.argmax(eg.p))
    window = 500
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for algo in (eg, ts):
        hit = (np.asarray(algo.arms) == best).astype(float)
        share = pd.Series(hit).rolling(window, min_periods=1).mean()
        ax.plot(share, label=algo.name)
    ax.set_xlabel("Trial")
    ax.set_ylabel(f"Share of best-arm pulls (window {window})")
    ax.set_title("How fast does each algorithm find the best ad?")
    ax.legend()
    ax.grid(alpha=0.3)
    viz._save(fig, "plot3_best_arm_share.png")

    logger.info(
        "Comparison | cumulative reward: "
        f"EG={eg.cumulative_rewards[-1]:.1f} vs TS={ts.cumulative_rewards[-1]:.1f}"
    )
    logger.info(
        "Comparison | cumulative regret: "
        f"EG={eg.cumulative_regrets[-1]:.1f} vs TS={ts.cumulative_regrets[-1]:.1f}"
    )
    winner = "ThompsonSampling" if ts.cumulative_regrets[-1] < eg.cumulative_regrets[-1] else "EpsilonGreedy"
    logger.info(f"Comparison | lower regret: {winner}")


def main():
    """Run both experiments, report, plot and compare."""
    logger.info(f"Bandit rewards = {BANDIT_REWARDS}, trials = {NUM_TRIALS}")

    eg = EpsilonGreedy(BANDIT_REWARDS).experiment(NUM_TRIALS)
    ts = ThompsonSampling(BANDIT_REWARDS).experiment(NUM_TRIALS)
    logger.debug(repr(eg))
    logger.debug(repr(ts))

    df_eg = eg.report()
    df_ts = ts.report()
    # combined CSV with {Bandit, Reward, Algorithm}
    pd.concat([df_eg, df_ts]).to_csv(os.path.join(OUTPUT_DIR, "bandit_rewards.csv"), index=False)

    viz = Visualization()
    viz.plot1(eg)
    viz.plot1(ts)
    comparison(eg, ts)


if __name__ == "__main__":
    main()
