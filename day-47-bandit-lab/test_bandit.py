"""Tests for bandit.py — run with: python -m unittest test_bandit -v"""

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from bandit import (  # noqa: E402
    AGENTS,
    BernoulliBandit,
    EpsilonGreedyAgent,
    RandomAgent,
    ThompsonSamplingAgent,
    UCB1Agent,
    compare,
    run_trial,
)

MEANS = [0.1, 0.3, 0.5, 0.9]
HORIZON = 1000


class TestBandit(unittest.TestCase):
    def test_pull_returns_binary(self):
        rng = np.random.default_rng(0)
        b = BernoulliBandit([0.2, 0.8], rng)
        self.assertTrue(all(b.pull(i) in (0, 1) for i in range(2) for _ in range(50)))

    def test_pull_rate_close_to_true_mean(self):
        rng = np.random.default_rng(1)
        b = BernoulliBandit([0.2, 0.8], rng)
        rates = [np.mean([b.pull(i) for _ in range(5000)]) for i in range(2)]
        self.assertAlmostEqual(rates[0], 0.2, delta=0.03)
        self.assertAlmostEqual(rates[1], 0.8, delta=0.03)

    def test_empty_arms_rejected(self):
        with self.assertRaises(ValueError):
            BernoulliBandit([], np.random.default_rng(0))

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):
            BernoulliBandit([0.5, 1.2], np.random.default_rng(0))

    def test_pull_out_of_range_rejected(self):
        b = BernoulliBandit([0.5], np.random.default_rng(0))
        with self.assertRaises(IndexError):
            b.pull(1)

    def test_best_mean(self):
        b = BernoulliBandit(MEANS, np.random.default_rng(0))
        self.assertEqual(b.best_mean, 0.9)


class TestAgents(unittest.TestCase):
    def test_all_agents_registered(self):
        self.assertEqual(set(AGENTS), {"random", "epsilon-greedy", "ucb1", "thompson"})

    def test_ucb_explores_each_arm_first(self):
        rng = np.random.default_rng(2)
        agent = UCB1Agent(4, rng)
        first_four = []
        for _ in range(4):
            arm = agent.select()
            first_four.append(arm)
            agent.update(arm, 1)
        # UCB pulls each unpulled arm in order before exploiting.
        self.assertEqual(sorted(first_four), [0, 1, 2, 3])

    def test_epsilon_greedy_explores_each_arm_first(self):
        rng = np.random.default_rng(2)
        agent = EpsilonGreedyAgent(4, rng, epsilon=0.0)
        first_four = []
        for _ in range(4):
            arm = agent.select()
            first_four.append(arm)
            agent.update(arm, 1)
        self.assertEqual(sorted(first_four), [0, 1, 2, 3])

    def test_epsilon_zero_is_pure_greedy_after_warmup(self):
        rng = np.random.default_rng(3)
        agent = EpsilonGreedyAgent(2, rng, epsilon=0.0)
        agent.update(0, 0)  # arm 0 mean 0
        agent.update(1, 1)  # arm 1 mean 1
        self.assertEqual(agent.select(), 1)

    def test_invalid_epsilon_rejected(self):
        with self.assertRaises(ValueError):
            EpsilonGreedyAgent(2, np.random.default_rng(0), epsilon=1.5)

    def test_invalid_ucb_c_rejected(self):
        with self.assertRaises(ValueError):
            UCB1Agent(2, np.random.default_rng(0), c=0)

    def test_thompson_prior_rejected(self):
        with self.assertRaises(ValueError):
            ThompsonSamplingAgent(2, np.random.default_rng(0), alpha=0)

    def test_update_tracks_counts_and_means(self):
        agent = RandomAgent(2, np.random.default_rng(0))
        agent.update(0, 1)
        agent.update(0, 0)
        agent.update(1, 1)
        self.assertEqual(list(agent.counts), [2, 1])
        self.assertAlmostEqual(agent.means[0], 0.5)
        self.assertAlmostEqual(agent.means[1], 1.0)


class TestTrials(unittest.TestCase):
    def test_single_arm_zero_regret(self):
        r = run_trial([0.7], UCB1Agent, 50, seed=0)
        self.assertEqual(r.cumulative_regret, 0.0)
        self.assertEqual(r.pulls, [50])

    def test_horizon_one(self):
        r = run_trial(MEANS, RandomAgent, 1, seed=0)
        self.assertEqual(len(r.regret_curve), 1)
        self.assertEqual(sum(r.pulls), 1)

    def test_invalid_horizon_rejected(self):
        with self.assertRaises(ValueError):
            run_trial(MEANS, RandomAgent, 0, seed=0)

    def test_same_seed_reproducible(self):
        a = run_trial(MEANS, ThompsonSamplingAgent, 200, seed=42)
        b = run_trial(MEANS, ThompsonSamplingAgent, 200, seed=42)
        self.assertEqual(a.regret_curve, b.regret_curve)
        self.assertEqual(a.pulls, b.pulls)

    def test_regret_curve_is_nondecreasing(self):
        r = run_trial(MEANS, UCB1Agent, 200, seed=5)
        self.assertTrue(all(x <= y for x, y in zip(r.regret_curve, r.regret_curve[1:])))

    def test_regret_bounded_by_gap_times_horizon(self):
        # Worst case: always pull the 0.1 arm, regret 0.8/round.
        r = run_trial(MEANS, RandomAgent, 100, seed=0)
        self.assertLessEqual(r.cumulative_regret, 0.8 * 100)

    def test_ucb_and_thompson_beat_random(self):
        s = compare(MEANS, horizon=HORIZON, trials=10, seed=7)
        self.assertLess(s["ucb1"]["mean_cumulative_regret"],
                        s["random"]["mean_cumulative_regret"])
        self.assertLess(s["thompson"]["mean_cumulative_regret"],
                        s["random"]["mean_cumulative_regret"])

    def test_learning_agents_favour_best_arm(self):
        s = compare(MEANS, horizon=HORIZON, trials=10, seed=7)
        for name in ("ucb1", "thompson", "epsilon-greedy"):
            pulls = s[name]["mean_pulls_per_arm"]
            self.assertGreater(pulls[3], pulls[0],
                               f"{name} should pull the 0.9 arm more than the 0.1 arm")
            self.assertGreater(pulls[3], HORIZON / 2,
                               f"{name} should spend most rounds on the best arm")

    def test_compare_returns_all_agents_and_curves(self):
        s = compare(MEANS, horizon=50, trials=3, seed=1)
        self.assertEqual(set(s), set(AGENTS))
        for name, v in s.items():
            self.assertEqual(len(v["mean_regret_curve"]), 50)
            self.assertEqual(len(v["mean_pulls_per_arm"]), 4)
            self.assertEqual(v["trials"], 3)


class TestCLI(unittest.TestCase):
    def test_cli_writes_results_json(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "results.json")
            proc = subprocess.run(
                [sys.executable, "bandit.py", "--arms", "0.2", "0.8",
                 "--horizon", "200", "--trials", "3", "--seed", "3",
                 "--out", out],
                cwd=str(Path(__file__).parent),
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(Path(out).read_text())
            self.assertEqual(set(data), set(AGENTS))
            self.assertLess(data["ucb1"]["mean_cumulative_regret"],
                            data["random"]["mean_cumulative_regret"])

    def test_cli_bad_horizon_exits_nonzero(self):
        proc = subprocess.run(
            [sys.executable, "bandit.py", "--horizon", "0"],
            cwd=str(Path(__file__).parent),
            capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
