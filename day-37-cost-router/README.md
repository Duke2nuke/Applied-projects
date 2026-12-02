# Day 37 — cost-router: LLM Cost-Optimisation Simulator (Day A: trending-skill)

A stdlib-only simulator that answers the question every AI team is asking
in Dec 2026: **how much can model routing + caching actually save, without
dropping quality?** It runs five routing strategies over a synthetic
workload and scores each on **cost per completed task** — not cost per
token — with a quality floor that fails any strategy whose success rate
drops too low.

## The trend

Cost optimisation / AI system design is the newly-named skill in the
Dec 2026 hiring data. Sources:

- **ayautomate, "AI Engineer Skills: 15 Required in 2026"** — "Cost
  optimization: caching and routing save 40-70% on production bills",
  and "if you cannot measure it, you cannot ship it" (offline eval set +
  cost-per-task tracking). https://www.ayautomate.com/blog/ai-engineer-skills-2026
- **ryzlabs, "AI agent costs: an engineering playbook to control spend"**
  (30 Nov 2026) — measure cost per completed task, attribute spend per
  agent/workflow, route easy steps to smaller models, cache stable prompt
  prefixes, prove every cheaper option with evals before switching.
  https://www.ryzlabs.com/b/ai-agent-cost-control
- **Medium, "80% of AI Leverage Comes From 5 Mechanics"** (Nov 2026) —
  "A token is not a unit of cost. A completed task is." Routing works
  because a small model at 1/50th the price is close enough on a narrow
  distribution; cached input is ~10x cheaper than fresh input.
  https://medium.com/@ahmed.devv25/80-of-ai-leverage-comes-from-5-mechanics-4f323330bd40
- **Daily trending summary, 1 Dec 2026** — cost optimisation split out
  as its own skill (previously folded into deployment); evals up 2pts to
  21% of technical AI postings; "proof of engineering" (measured evals,
  cost/latency numbers) named as the hiring differentiator.

## What it does

`cost_router.py` simulates a support-agent-style workload (1,000 tasks by
default: 50% easy / 30% medium / 20% hard, 25% repeats) against a
three-tier model catalogue in `models.json`, under five strategies:

| Strategy | Idea |
| --- | --- |
| `flagship-only` | Baseline: every task to the expensive model |
| `cheap-only` | Every task to the small model |
| `tier-router` | Easy -> small, medium -> standard, hard -> flagship |
| `cascade` | Try small, escalate on low confidence, up to flagship |
| `cache-router` | Tier-router, but repeat prompts served from a semantic cache first |

Each simulated call draws a confidence and a success outcome from the
model's per-difficulty probabilities (seeded, so runs are reproducible).
The report gives success rate, total cost, cost per completed task, mean
latency, cache hits, saving vs the flagship baseline, and a PASS/FAIL
verdict against `--min-success` (default 0.90).

## How to run

No dependencies — Python 3.10+ standard library only.

```bash
python3 cost_router.py
python3 cost_router.py --tasks 1000 --seed 42 --repeat-rate 0.25 \
    --min-success 0.90 --json results.json
python3 -m unittest test_cost_router -v   # 21 tests
```

Bring your own prices: edit `models.json` (or pass `--models other.json`).
**The shipped prices are DEMO values, clearly labelled in the file — not
real vendor prices.** Success/confidence numbers are assumptions for the
simulation, not measured benchmarks.

## Results (actually run)

Default run: 1,000 tasks, seed 42, 25% repeats, quality floor 0.90.
Full report in `results.json`.

| Strategy | Success | Total cost | $ / completed | Mean latency | Cache hits | Saving | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flagship-only | 0.98 | $17.10 | $0.0175 | 112.8 ms | 0 | — | PASS |
| cheap-only | 0.81 | $0.51 | $0.0006 | 22.6 ms | 0 | 96.4% | **FAIL** |
| tier-router | 0.95 | $10.21 | $0.0108 | 77.7 ms | 0 | 38.3% | PASS |
| cascade | 0.86 | $3.61 | $0.0042 | 52.1 ms | 0 | 76.0% | **FAIL** |
| cache-router | 0.97 | $8.31 | $0.0086 | 63.8 ms | 205 | 50.8% | PASS |

**Recommended: cache-router — $0.0086 per completed task, 50.8% cheaper
than flagship-only at 0.97 success.**

The interesting finding is the cascade: it looks cheapest of the
"smart" strategies ($0.0042/done) but **fails the quality floor at 0.86
success**. Escalating on low confidence does not fix the case that
matters — the small model being *confident but wrong*. A confident wrong
answer is accepted and never escalated. That is exactly why the tool
gates on a measured success rate instead of trusting the routing logic:
the cheapest design that looks right on paper can be the one that ships
bad answers. (With 0% repeats, cache-router degrades to tier-router, as
expected — 35.6% saving, 0.95 success on seed 7.)

## 2-minute explainer

**Problem.** LLM bills grow even as token prices fall, because agentic
work runs many calls per task. Teams cut the bill by routing and caching,
but usually argue about it from vibes — "small models are cheaper" — and
only discover the quality cost after shipping.

**Approach.** I built a simulator that makes the trade-off measurable
before any real money is spent: a deterministic synthetic workload with
known difficulty mix and repeat rate, a three-tier model catalogue with
per-difficulty success and confidence, and five strategies from
flagship-only to cache-first routing. Every strategy is scored on the
same metric the business cares about — cost per *completed* task — and
gated on a success floor, so a strategy that saves money by failing
tasks is flagged, not celebrated.

**Results.** On the default workload, cache-first routing halves the
bill (50.8% saving, $0.0086 vs $0.0175 per completed task) while keeping
0.97 success. Plain tier routing saves 38.3%. The cascade is the cautionary
tale: 76% cheaper, but 0.86 success — below the floor — because confident
errors never escalate.

**Limits.** This is a simulation, not a benchmark: prices are demo
values, success probabilities are assumptions, latency is a linear token
model, and each strategy draws from its own seeded random stream, so
small cross-strategy differences include sampling noise. The honest use
is to replace `models.json` with your provider's real rates and measured
per-tier success on your own traffic, then re-run — the decision
machinery (strategies, cost-per-completed-task, quality gate) is the
reusable part.

## Files

- `cost_router.py` — the simulator + CLI (stdlib only)
- `models.json` — demo three-tier catalogue (DEMO prices — replace them)
- `results.json` — the default run's report, as actually produced
- `test_cost_router.py` — 21 tests (cost maths, routing decisions,
  cascade escalation, cache hits, quality-floor verdicts, determinism)
