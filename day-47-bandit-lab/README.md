# Day 47 — Bandit Lab: Comparing Exploration Strategies on Multi-Armed Bandits (Day B: AI/ML Python)

A small, fully reproducible experiment bench for the **exploration vs
exploitation** problem: four strategies play the same synthetic
Bernoulli bandit, and we compare them by cumulative regret.

## The problem

You have K slot machines (arms), each paying out with a different
unknown probability. Every round you pick one arm and get a 0/1 reward.
Pull the best arm every time and you earn the most — but you don't know
which arm is best until you've tried them. Explore too much and you
waste rounds on bad arms; exploit too early and you lock onto a
mediocre arm. This is the same trade-off behind A/B testing, ad
placement, recommendation ranking, and RL action selection.

## What it does

    python bandit.py --arms 0.1 0.3 0.5 0.9 --horizon 1000 --trials 20 --seed 7
    python bandit.py --arms 0.1 0.3 0.5 0.9 --horizon 1000 --trials 20 --seed 7 --plot regret.png

Four agents, all seeded and reproducible:

| Agent | Rule |
|---|---|
| `random` | Picks an arm uniformly at random (baseline — no learning). |
| `epsilon-greedy` | Pulls each arm once, then explores with probability ε (default 0.1) and otherwise takes the best observed mean. |
| `ucb1` | Pulls each arm once, then takes `argmax(mean + c·sqrt(2·ln t / n))` — an arm's bonus shrinks as it gets pulled more. Default `c = 2`. |
| `thompson` | Beta-Bernoulli Thompson sampling: samples a plausible success rate for each arm from its posterior and pulls the highest sample. |

Every agent faces the same arm means and the same per-trial seed, so
the reward streams are identical up to each agent's own choices — the
comparison is apples to apples. Output is a JSON summary
(`results.json`): mean cumulative regret ± std, mean total reward, and
mean pulls per arm over all trials, plus the full mean regret curve.
`--plot` saves the regret curves as a PNG (needs matplotlib).

## Results (actually run, 2026-12-12)

Setup: 4 synthetic Bernoulli arms with true means 0.1 / 0.3 / 0.5 /
0.9, horizon 1000 rounds, 20 trials, seed 7. Regret per round is
`best_mean − mean of the arm pulled`, so the maximum possible regret
is 0.8 × 1000 = 800.

| Agent | Mean cumulative regret | Mean total reward | Best-arm pulls / 1000 |
|---|---|---|---|
| random | 450.03 ± 6.81 | 451.4 | 252.7 |
| epsilon-greedy (ε=0.1) | 48.18 ± 8.48 | 851.1 | 919.6 |
| ucb1 (c=2) | 132.96 ± 7.43 | 764.6 | 753.1 |
| **thompson** | **9.71 ± 2.72** | **886.4** | **982.0** |

Thompson sampling wins by a wide margin: it spends 98% of rounds on
the best arm and ends with roughly 5× less regret than epsilon-greedy.
The surprise is UCB1 — the textbook algorithm — coming third. That is
not a bug: with `c = 2` the exploration bonus is twice the standard
UCB1 value, so it keeps over-exploring arms it already knows are bad.
Re-running with the textbook `c = 1` drops UCB1's regret to 51.73
(best-arm pulls 901.8), essentially tied with epsilon-greedy. The
lesson is the tuning point itself: the confidence-bound constant is a
real hyperparameter, and "UCB" without it specified is underspecified.

## How to run

```bash
pip install -r requirements.txt   # numpy; matplotlib only for --plot
python -m unittest test_bandit -v  # 25 tests
python bandit.py --arms 0.1 0.3 0.5 0.9 --horizon 1000 --trials 20 --seed 7 --plot regret.png
```

Try your own bandit: `--arms 0.4 0.45 0.5` (close arms — regret grows
for everyone), or `--horizon 200` (short horizon — exploration pays
off less). `--epsilon` changes the epsilon-greedy rate.

## Limits

- Rewards are **synthetic Bernoulli draws**, not real user or click
  data — the numbers prove the algorithms behave correctly, not that
  any strategy wins on a real product.
- Stationary arms only: true means never drift, so there is no
  non-stationary / contextual / adversarial bandit handling here.
- UCB1 and epsilon-greedy pull each arm once up front; with many arms
  and a short horizon that warm-up dominates.
- Thompson sampling here is Beta-Bernoulli only — it assumes binary
  rewards.

## 2-minute explainer

**Problem:** you have to choose between options whose payoffs you
don't know, and every choice both earns reward and teaches you
something — explore or exploit?

**Approach:** I built the simplest version of that problem, a
Bernoulli bandit with four arms, and four classic strategies:
random, epsilon-greedy, UCB1, and Thompson sampling. Each strategy
plays the same bandit for 1,000 rounds, 20 times with different seeds,
and I score them by cumulative regret — how much reward they gave up
versus always pulling the best arm.

**Results:** Thompson sampling wins clearly at 9.7 mean regret versus
48 for epsilon-greedy and 450 for random. The interesting result is
UCB1 at 133: the default exploration constant is too aggressive for
this problem, and halving it to the textbook value brings it down to
52 — so the constant matters as much as the algorithm choice.

**Limits:** synthetic stationary binary rewards only; no drift, no
context, no real-world data. The takeaway is the method and the
tuning insight, not a claim about production systems.
