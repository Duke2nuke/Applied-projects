# Day 49 — harness-recovery: Failure-Recovery Layer for Agent Tool Calls

**Day A: trending-skill build.** The trend: agent *harness* engineering —
the reliability layer around the model (context, permissions, evaluation,
state, error recovery) — plus failure recovery as a named agent-engineer
skill. Sources: the 13 Dec 2026 trending-skills summary (observability /
tracing in 42% of 340 AI Agent Engineer ads, evals 35%, guardrails 22%;
failure recovery named as a gap with zero evidence in my stack) and a
fresh search on 14 Dec 2026 ("The New Job Is AI Systems Engineer", dev.to,
Dec 2026: harness engineering, evaluation, observability, deterministic
guardrails, failure design as the five domains).

## What it does

Agents call tools and APIs that fail transiently — timeouts, 429s, 503s,
short outages. Retrying naively is its own failure mode: it hammers a
struggling service, burns the task's time budget, and can repeat a
non-idempotent action (a second refund, a second email). This is the
small deterministic core of a recovery harness, stdlib only:

- **RetryPolicy** — exponential backoff with seeded jitter (so many
  clients do not retry in the same instant), attempt cap, and a total
  deadline budget that stops sleeping once the task has given up.
- **CircuitBreaker** — closed / open / half-open. After 5 consecutive
  failed *requests* (not attempts — counting attempts trips it on
  ordinary flakiness retries would absorb; the simulation caught exactly
  that bug), calls fail fast for a 10s cooldown, then one probe decides.
  Permanent 4xx errors do not count: they are the caller's fault, not
  the dependency's health.
- **IdempotencyGuard** — refuses to retry a non-idempotent call without
  an idempotency key, and caches the result per key so a duplicate call
  returns the first result instead of executing twice.
- **execute()** — runs a callable through policy + breaker + optional
  fallback, recording an attempt trace (start time, outcome, delay) for
  observability. Fallback results are labelled `used_fallback=True` so
  degraded data is never mistaken for fresh data.
- **FlakyService + strategy comparison** — a seeded synthetic dependency
  (30% random failures, one 60s outage) on a virtual clock, so three
  strategies face identical conditions with no real sleeping.

## Run it

```bash
python3 harness_recovery.py              # strategy comparison table
python3 harness_recovery.py --json       # machine-readable
python3 harness_recovery.py --tasks 1000 --seed 7
python3 test_harness_recovery.py         # 18 tests, no pytest needed
```

No dependencies; Python 3.10+.

## Measured result (synthetic, seed 42, 500 tasks)

Tasks arrive every 0.5 virtual seconds and run concurrently; the service
fails 30% of calls at random and is fully down from t=100 to t=160.
Full output in `examples/report.txt` and `examples/strategy-comparison.json`.

| strategy | success | fallback | service calls | calls/task | mean s | p95 s |
|---|---|---|---|---|---|---|
| no-retry | 50.8% | 0.0% | 500 | 1.000 | 0.200 | 0.200 |
| naive-retry (4 immediate) | 75.2% | 0.0% | 1,034 | 2.068 | 0.414 | 0.800 |
| harness (backoff+jitter+breaker+fallback) | 71.6% | 28.4% | 563 | 1.126 | 0.482 | 1.695 |

The honest read: the harness is **not** a free win. It makes 46% fewer
calls than naive retry (563 vs 1,034) and never hard-fails — every task
ends in success or a labelled fallback, where naive retry leaves 24.8%
of tasks outright failed — but its raw success rate is slightly *lower*
(71.6% vs 75.2%, because the breaker rejects some tasks that would have
succeeded after a probe failure re-opens it) and its p95 latency is
worse (1.70s vs 0.80s, the price of backoff). The breaker opened 5 times
and rejected 130 calls fail-fast during the outage instead of hitting
the dead service. Which trade-off is right depends on whether the
dependency is rate-limited / expensive and whether a labelled fallback
beats an error — that judgment is the engineering.

## 2-minute interview explainer

- **Problem:** agent tool calls fail transiently, and the obvious fix —
  retry immediately a few times — creates retry storms, wastes budget,
  and can double-execute non-idempotent actions.
- **Approach:** a small harness layer: exponential backoff with jitter
  and a deadline budget, a circuit breaker judged per-request with a
  half-open probe, an idempotency guard that refuses blind retries of
  non-idempotent calls, labelled fallback, and an attempt trace. A
  seeded virtual-clock simulation compares no-retry, naive retry, and
  the harness on identical failure conditions.
- **Results:** 46% fewer calls than naive retry and zero hard failures
  (28.4% labelled fallback) against naive's 24.8% outright failures, at
  the cost of slightly lower raw success (71.6% vs 75.2%) and worse p95
  latency. 18/18 tests passing.
- **Limits:** the service is synthetic — independent random failures
  plus one clean outage window; real dependencies have correlated
  failures, variable latency, and rate-limit headers (Retry-After)
  this does not model. The breaker is shared state judged in arrival
  order, an approximation of concurrent access with no locking. Tuning
  (threshold, cooldown, attempts) is textbook-default, not fitted; the
  right values depend on the dependency. No real network calls are made.

## Why anyone would use this

Anyone wiring an agent (or any service) to a flaky API needs this layer
between "call the tool" and "the tool ran". The idempotency guard alone
prevents the classic double-refund / double-email bug, and the breaker
keeps a dead dependency from consuming every task's full retry budget.

MIT licence — see `LICENSE`. Contributions welcome: Retry-After support
and a rolling-window failure-rate breaker are the obvious next steps.
