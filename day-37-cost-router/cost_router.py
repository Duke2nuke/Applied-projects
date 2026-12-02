"""cost_router.py — LLM cost-optimisation simulator: model routing, cascade,
and semantic caching, scored on cost per *completed* task.

The trending skill this practises is cost optimisation / AI system design
(Dec 2026): routing easy work to cheap models, escalating only when needed,
and caching repeats — then proving the saving with a measured eval instead
of assuming it. See README.md for the trend sources.

Everything here is a *simulation* over a synthetic workload: model prices
are DEMO values from models.json (replace them with your provider's current
rates), and per-model success probabilities are assumptions, not measured
benchmarks. The value is the decision machinery — the routing strategies,
the cost-per-completed-task metric, and the quality-floor gate — which is
exactly what you would run against real traffic logs.

Usage:
    python3 cost_router.py [--tasks N] [--seed N] [--repeat-rate F]
                           [--min-success F] [--models FILE] [--json FILE]
"""

import argparse
import json
import random
import sys

# Difficulty -> (input token range, output token range)
TOKEN_RANGES = {
    "easy": ((200, 800), (50, 300)),
    "medium": ((500, 2000), (150, 800)),
    "hard": ((1500, 6000), (500, 2500)),
}
DIFFICULTY_MIX = (("easy", 0.50), ("medium", 0.30), ("hard", 0.20))

# Confidence below this escalates to the next tier in the cascade strategy.
CONFIDENCE_THRESHOLD = 0.70
# A cache hit costs almost nothing and is fast; the numbers are assumptions.
CACHE_COST_PER_HIT = 0.00002
CACHE_LATENCY_MS = 5.0
# Probability that a repeated prompt actually hits the semantic cache.
CACHE_HIT_PROBABILITY = 0.85

STRATEGIES = ("flagship-only", "cheap-only", "tier-router", "cascade",
              "cache-router")


class Model:
    """One model tier in the catalogue (prices are DEMO values)."""

    def __init__(self, name, price_in_per_m, price_out_per_m,
                 latency_ms_per_1k, success, confidence):
        self.name = name
        self.price_in_per_m = price_in_per_m
        self.price_out_per_m = price_out_per_m
        self.latency_ms_per_1k = latency_ms_per_1k
        # success[difficulty] and confidence[difficulty]: 0..1
        self.success = success
        self.confidence = confidence

    def call_cost(self, in_tokens, out_tokens):
        return (in_tokens / 1_000_000 * self.price_in_per_m
                + out_tokens / 1_000_000 * self.price_out_per_m)

    def call_latency_ms(self, in_tokens, out_tokens):
        return (in_tokens + out_tokens) / 1000.0 * self.latency_ms_per_1k


def load_models(path):
    """Load a model catalogue. Raises ValueError on a bad config."""
    with open(path) as fh:
        raw = json.load(fh)
    models = {}
    for name, spec in raw["models"].items():
        for diff in ("easy", "medium", "hard"):
            if diff not in spec["success"] or diff not in spec["confidence"]:
                raise ValueError(
                    f"model {name!r} is missing {diff!r} in success/confidence")
        models[name] = Model(
            name,
            float(spec["price_in_per_m"]),
            float(spec["price_out_per_m"]),
            float(spec["latency_ms_per_1k"]),
            spec["success"],
            spec["confidence"],
        )
    for tier in ("small", "standard", "flagship"):
        if tier not in models:
            raise ValueError(f"catalogue is missing required tier {tier!r}")
    return models


class Task:
    __slots__ = ("id", "difficulty", "in_tokens", "out_tokens", "prompt_id")

    def __init__(self, id, difficulty, in_tokens, out_tokens, prompt_id):
        self.id = id
        self.difficulty = difficulty
        self.in_tokens = in_tokens
        self.out_tokens = out_tokens
        self.prompt_id = prompt_id


def generate_workload(n_tasks, repeat_rate, seed):
    """Deterministic synthetic workload. repeat_rate is the fraction of tasks
    that repeat an earlier prompt (so a cache can help)."""
    if n_tasks < 0:
        raise ValueError("n_tasks must be >= 0")
    if not 0.0 <= repeat_rate <= 1.0:
        raise ValueError("repeat_rate must be between 0 and 1")
    rng = random.Random(seed)
    tasks = []
    for i in range(n_tasks):
        roll = rng.random()
        acc = 0.0
        difficulty = "hard"
        for name, weight in DIFFICULTY_MIX:
            acc += weight
            if roll < acc:
                difficulty = name
                break
        (lo_in, hi_in), (lo_out, hi_out) = TOKEN_RANGES[difficulty]
        in_tokens = rng.randint(lo_in, hi_in)
        out_tokens = rng.randint(lo_out, hi_out)
        if tasks and rng.random() < repeat_rate:
            prompt_id = rng.choice(tasks).prompt_id
        else:
            prompt_id = f"prompt-{i}"
        tasks.append(Task(i, difficulty, in_tokens, out_tokens, prompt_id))
    return tasks


def _attempt(model, task, rng):
    """One model call. Returns (cost, latency_ms, succeeded, confident)."""
    cost = model.call_cost(task.in_tokens, task.out_tokens)
    latency = model.call_latency_ms(task.in_tokens, task.out_tokens)
    confident = rng.random() < model.confidence[task.difficulty]
    succeeded = rng.random() < model.success[task.difficulty]
    return cost, latency, succeeded, confident


def _run_one(strategy, task, models, rng, cache):
    """Run one task under one strategy.

    Returns (cost, latency_ms, succeeded, model_calls, cache_hit).
    `cache` is a set of prompt_ids already served (mutated on success).
    """
    small, standard, flagship = (models["small"], models["standard"],
                                 models["flagship"])
    if strategy == "flagship-only":
        cost, lat, ok, _ = _attempt(flagship, task, rng)
        return cost, lat, ok, 1, False
    if strategy == "cheap-only":
        cost, lat, ok, _ = _attempt(small, task, rng)
        return cost, lat, ok, 1, False
    if strategy == "tier-router":
        model = {"easy": small, "medium": standard, "hard": flagship}[
            task.difficulty]
        cost, lat, ok, _ = _attempt(model, task, rng)
        return cost, lat, ok, 1, False
    if strategy == "cascade":
        cost = lat = 0.0
        calls = 0
        for model in (small, standard, flagship):
            c, l, ok, confident = _attempt(model, task, rng)
            cost += c
            lat += l
            calls += 1
            if not confident and model is not flagship:
                continue  # escalate: cheap answer not trusted
            return cost, lat, ok, calls, False
        return cost, lat, False, calls, False  # unreachable
    if strategy == "cache-router":
        if task.prompt_id in cache and rng.random() < CACHE_HIT_PROBABILITY:
            return CACHE_COST_PER_HIT, CACHE_LATENCY_MS, True, 0, True
        model = {"easy": small, "medium": standard, "hard": flagship}[
            task.difficulty]
        cost, lat, ok, _ = _attempt(model, task, rng)
        if ok:
            cache.add(task.prompt_id)
        return cost, lat, ok, 1, False
    raise ValueError(f"unknown strategy {strategy!r}")


def run_strategy(strategy, tasks, models, seed):
    """Run a whole workload under one strategy. Deterministic per seed."""
    rng = random.Random(f"{seed}:{strategy}")
    cache = set()
    total_cost = 0.0
    total_latency = 0.0
    succeeded = 0
    calls = 0
    cache_hits = 0
    for task in tasks:
        cost, lat, ok, n_calls, hit = _run_one(strategy, task, models, rng,
                                               cache)
        total_cost += cost
        total_latency += lat
        succeeded += 1 if ok else 0
        calls += n_calls
        cache_hits += 1 if hit else 0
    n = len(tasks)
    return {
        "strategy": strategy,
        "tasks": n,
        "succeeded": succeeded,
        "success_rate": (succeeded / n) if n else 0.0,
        "total_cost": round(total_cost, 6),
        "cost_per_completed": round(total_cost / succeeded, 6) if succeeded else None,
        "mean_latency_ms": round(total_latency / n, 1) if n else 0.0,
        "model_calls": calls,
        "cache_hits": cache_hits,
    }


def evaluate(tasks, models, seed, min_success):
    """Run every strategy; flag any below the quality floor; pick the
    cheapest strategy that still clears the floor."""
    results = [run_strategy(s, tasks, models, seed) for s in STRATEGIES]
    baseline = next(r for r in results if r["strategy"] == "flagship-only")
    for r in results:
        r["verdict"] = "PASS" if r["success_rate"] >= min_success else "FAIL"
        base = baseline["cost_per_completed"]
        mine = r["cost_per_completed"]
        r["saving_vs_flagship_pct"] = (
            round(100.0 * (base - mine) / base, 1)
            if base and mine is not None else 0.0)
    passing = [r for r in results if r["verdict"] == "PASS"]
    recommended = min(passing, key=lambda r: r["cost_per_completed"] or float("inf")) \
        if passing else None
    return {
        "tasks": len(tasks),
        "seed": seed,
        "min_success": min_success,
        "baseline_cost_per_completed": baseline["cost_per_completed"],
        "strategies": results,
        "recommended": recommended["strategy"] if recommended else None,
    }


def format_table(report):
    lines = []
    lines.append(f"Workload: {report['tasks']} tasks (seed {report['seed']}), "
                 f"quality floor: success >= {report['min_success']:.2f}")
    header = (f"{'strategy':<14} {'succ':>5} {'cost':>9} "
              f"{'$/done':>8} {'lat ms':>7} {'cache':>5} {'save%':>6}  verdict")
    lines.append(header)
    lines.append("-" * len(header))
    for r in report["strategies"]:
        cpd = f"{r['cost_per_completed']:.4f}" if r["cost_per_completed"] is not None else "  n/a  "
        lines.append(
            f"{r['strategy']:<14} {r['success_rate']:>5.2f} "
            f"${r['total_cost']:>8.4f} {cpd:>8} "
            f"{r['mean_latency_ms']:>7.1f} {r['cache_hits']:>5} "
            f"{r['saving_vs_flagship_pct']:>5.1f}%  {r['verdict']}")
    lines.append("")
    if report["recommended"]:
        best = next(r for r in report["strategies"]
                    if r["strategy"] == report["recommended"])
        lines.append(
            f"Recommended: {report['recommended']} — "
            f"${best['cost_per_completed']:.4f} per completed task "
            f"({best['saving_vs_flagship_pct']:.1f}% cheaper than flagship-only, "
            f"success {best['success_rate']:.2f}).")
    else:
        lines.append("No strategy clears the quality floor — raise the floor "
                     "or improve the cheap tiers.")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Simulate LLM routing strategies and score them on cost "
                    "per completed task.")
    parser.add_argument("--tasks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat-rate", type=float, default=0.25)
    parser.add_argument("--min-success", type=float, default=0.90)
    parser.add_argument("--models", default="models.json")
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)

    models = load_models(args.models)
    tasks = generate_workload(args.tasks, args.repeat_rate, args.seed)
    report = evaluate(tasks, models, args.seed, args.min_success)
    print(format_table(report))
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nReport written to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
