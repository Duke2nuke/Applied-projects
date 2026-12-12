"""Multi-armed bandit lab: compare exploration strategies on Bernoulli bandits.

Agents: Random, Epsilon-Greedy, UCB1, Thompson Sampling (Beta-Bernoulli).
Everything is seeded and reproducible; rewards are synthetic Bernoulli draws,
labelled as such in every output.

Run:  python bandit.py --arms 0.1 0.3 0.5 0.9 --horizon 1000 --trials 20 --seed 7
      python bandit.py --arms 0.1 0.3 0.5 0.9 --horizon 1000 --trials 20 --seed 7 --plot regret.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

@dataclass
class BernoulliBandit:
    """K-armed bandit; pulling arm i returns 1 with probability means[i]."""

    means: list[float]
    rng: np.random.Generator

    def __post_init__(self) -> None:
        if not self.means:
            raise ValueError("bandit needs at least one arm")
        if any(not 0.0 <= p <= 1.0 for p in self.means):
            raise ValueError("arm means must be probabilities in [0, 1]")

    @property
    def n_arms(self) -> int:
        return len(self.means)

    @property
    def best_mean(self) -> float:
        return max(self.means)

    def pull(self, arm: int) -> int:
        if not 0 <= arm < self.n_arms:
            raise IndexError(f"arm {arm} out of range for {self.n_arms} arms")
        return int(self.rng.random() < self.means[arm])


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

class BaseAgent:
    """One decision per round; `select` then `update` with the reward."""

    name = "base"

    def __init__(self, n_arms: int, rng: np.random.Generator) -> None:
        self.n_arms = n_arms
        self.rng = rng
        self.counts = np.zeros(n_arms, dtype=int)
        self.rewards = np.zeros(n_arms, dtype=float)
        self.t = 0  # rounds played so far

    def select(self) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: int) -> None:
        self.counts[arm] += 1
        self.rewards[arm] += reward
        self.t += 1

    @property
    def means(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(self.counts > 0, self.rewards / np.maximum(self.counts, 1), 0.0)
        return out


class RandomAgent(BaseAgent):
    name = "random"

    def select(self) -> int:
        return int(self.rng.integers(self.n_arms))


class EpsilonGreedyAgent(BaseAgent):
    """Pull each arm once, then epsilon of the time explore, else exploit."""

    name = "epsilon-greedy"

    def __init__(self, n_arms: int, rng: np.random.Generator, epsilon: float = 0.1) -> None:
        super().__init__(n_arms, rng)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.epsilon = epsilon

    def select(self) -> int:
        unpulled = np.flatnonzero(self.counts == 0)
        if len(unpulled):
            return int(unpulled[0])
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        return int(np.argmax(self.means))


class UCB1Agent(BaseAgent):
    """Pull each arm once, then argmax(mean + c * sqrt(2 ln t / n))."""

    name = "ucb1"

    def __init__(self, n_arms: int, rng: np.random.Generator, c: float = 2.0) -> None:
        super().__init__(n_arms, rng)
        if c <= 0:
            raise ValueError("c must be positive")
        self.c = c

    def select(self) -> int:
        unpulled = np.flatnonzero(self.counts == 0)
        if len(unpulled):
            return int(unpulled[0])
        bonus = self.c * np.sqrt(2.0 * math.log(self.t) / self.counts)
        return int(np.argmax(self.means + bonus))


class ThompsonSamplingAgent(BaseAgent):
    """Beta-Bernoulli Thompson sampling; prior Beta(alpha, beta) per arm."""

    name = "thompson"

    def __init__(
        self,
        n_arms: int,
        rng: np.random.Generator,
        alpha: float = 1.0,
        beta: float = 1.0,
    ) -> None:
        super().__init__(n_arms, rng)
        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be positive")
        self.alpha = alpha
        self.beta = beta

    def select(self) -> int:
        samples = self.rng.beta(
            self.alpha + self.rewards,
            self.beta + self.counts - self.rewards,
        )
        return int(np.argmax(samples))


AGENTS: dict[str, type[BaseAgent]] = {
    "random": RandomAgent,
    "epsilon-greedy": EpsilonGreedyAgent,
    "ucb1": UCB1Agent,
    "thompson": ThompsonSamplingAgent,
}


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

@dataclass
class TrialResult:
    agent: str
    cumulative_regret: float
    total_reward: int
    pulls: list[int]
    regret_curve: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "agent": self.agent,
            "cumulative_regret": round(self.cumulative_regret, 4),
            "total_reward": self.total_reward,
            "pulls": self.pulls,
            "regret_curve": [round(r, 4) for r in self.regret_curve],
        }


def run_trial(means: list[float], agent_cls: type[BaseAgent], horizon: int,
              seed: int, **agent_kwargs) -> TrialResult:
    """One seeded trial; the bandit and the agent share one RNG stream."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    rng = np.random.default_rng(seed)
    bandit = BernoulliBandit(list(means), rng)
    agent = agent_cls(bandit.n_arms, rng, **agent_kwargs)
    regret = 0.0
    curve: list[float] = []
    total_reward = 0
    for _ in range(horizon):
        arm = agent.select()
        reward = bandit.pull(arm)
        agent.update(arm, reward)
        regret += bandit.best_mean - bandit.means[arm]
        curve.append(regret)
        total_reward += reward
    return TrialResult(
        agent=agent_cls.name,
        cumulative_regret=regret,
        total_reward=total_reward,
        pulls=[int(c) for c in agent.counts],
        regret_curve=curve,
    )


def compare(means: list[float], horizon: int = 1000, trials: int = 20,
            seed: int = 7) -> dict[str, dict]:
    """Mean cumulative regret per agent over `trials` seeded trials.

    Every agent faces the same bandit means and the same per-trial seed,
    so the reward streams are identical up to the agent's own choices.
    """
    summary: dict[str, dict] = {}
    for name, cls in AGENTS.items():
        trial_results = [
            run_trial(means, cls, horizon, seed * 1000 + i)
            for i in range(trials)
        ]
        regrets = np.array([r.cumulative_regret for r in trial_results])
        mean_curve = np.mean(
            [r.regret_curve for r in trial_results], axis=0
        ).tolist()
        mean_pulls = np.mean([r.pulls for r in trial_results], axis=0).tolist()
        summary[name] = {
            "mean_cumulative_regret": round(float(regrets.mean()), 2),
            "std_cumulative_regret": round(float(regrets.std(ddof=1)), 2),
            "mean_total_reward": round(
                float(np.mean([r.total_reward for r in trial_results])), 1
            ),
            "mean_pulls_per_arm": [round(p, 1) for p in mean_pulls],
            "mean_regret_curve": [round(r, 2) for r in mean_curve],
            "trials": trials,
            "horizon": horizon,
            "arms": list(means),
        }
    return summary


def plot_regret(summary: dict[str, dict], path: str) -> None:
    """Save a mean cumulative-regret curve plot (matplotlib optional)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, s in summary.items():
        plt.plot(s["mean_regret_curve"], label=name)
    plt.xlabel("Round")
    plt.ylabel("Mean cumulative regret")
    plt.title("Multi-armed bandits: cumulative regret vs rounds (synthetic)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare bandit exploration strategies on synthetic Bernoulli arms."
    )
    parser.add_argument("--arms", type=float, nargs="+",
                        default=[0.1, 0.3, 0.5, 0.9],
                        help="true success probability per arm (default: 0.1 0.3 0.5 0.9)")
    parser.add_argument("--horizon", type=int, default=1000)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epsilon", type=float, default=0.1,
                        help="epsilon-greedy exploration rate")
    parser.add_argument("--out", type=str, default="results.json",
                        help="where to write the JSON summary")
    parser.add_argument("--plot", type=str, default=None,
                        help="optional path for a regret-curve PNG")
    args = parser.parse_args(argv)

    if args.horizon < 1 or args.trials < 1:
        print("error: --horizon and --trials must be >= 1", file=sys.stderr)
        return 2

    # epsilon is the only agent parameter exposed on the CLI; keep the
    # comparison honest by rebuilding the epsilon-greedy class binding.
    original = AGENTS["epsilon-greedy"]
    try:
        class _Eps(EpsilonGreedyAgent):
            name = "epsilon-greedy"

            def __init__(self, n_arms, rng):
                super().__init__(n_arms, rng, epsilon=args.epsilon)

        AGENTS["epsilon-greedy"] = _Eps
        summary = compare(args.arms, args.horizon, args.trials, args.seed)
    finally:
        AGENTS["epsilon-greedy"] = original

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"arms={args.arms} horizon={args.horizon} trials={args.trials} seed={args.seed}")
    for name, s in summary.items():
        best = s["mean_pulls_per_arm"][-1]
        print(
            f"{name:15s} mean regret {s['mean_cumulative_regret']:7.2f} "
            f"(+/- {s['std_cumulative_regret']:5.2f})  "
            f"mean reward {s['mean_total_reward']:6.1f}  "
            f"best-arm pulls {best:6.1f}/{args.horizon}"
        )
    print(f"wrote {args.out}")
    if args.plot:
        plot_regret(summary, args.plot)
        print(f"wrote {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
