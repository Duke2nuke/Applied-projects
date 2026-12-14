"""harness-recovery: a failure-recovery layer for agent tool calls.

Agents call tools and APIs that fail transiently: timeouts, 429s, 503s,
short outages. Retrying naively is its own failure mode -- it hammers a
struggling service (retry storm), burns the task's time budget, and can
repeat a non-idempotent action (a second refund, a second email).

This module is the small deterministic core of a recovery harness:

- RetryPolicy      exponential backoff with seeded jitter, a cap on
                   attempts, and a total deadline budget.
- CircuitBreaker   closed / open / half-open state machine: after N
                   consecutive failures, calls fail fast for a cooldown
                   instead of piling onto a dead dependency; one probe
                   call decides whether to close again.
- IdempotencyGuard refuses to retry a non-idempotent call unless an
                   idempotency key is supplied, and caches the result
                   per key so a duplicate call returns the first result
                   instead of executing twice.
- execute()        runs a callable through policy + breaker + optional
                   fallback, recording an attempt trace (observability).
- FlakyService     a seeded synthetic dependency (random failures plus
                   outage windows) so strategies can be compared on
                   identical conditions with a virtual clock -- no real
                   sleeping, fully reproducible.

Stdlib only. Run `python3 harness_recovery.py` for the strategy
comparison, `--json` for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from dataclasses import dataclass, field


class TransientError(Exception):
    """A failure worth retrying (timeout, 429, 503, connection reset)."""


class PermanentError(Exception):
    """A failure retrying cannot fix (400, 404, validation)."""


class CircuitOpenError(Exception):
    """Raised instead of calling a dependency the breaker has cut off."""


class NonIdempotentRetryError(Exception):
    """Raised when a retry is requested for a non-idempotent call with
    no idempotency key -- repeating it could double-execute the action."""


class FakeClock:
    """Virtual clock: sleep() advances time instantly. Makes backoff and
    breaker cooldowns testable and simulations reproducible."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("cannot sleep a negative duration")
        self.now += seconds


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 0.5        # seconds before first retry
    multiplier: float = 2.0        # exponential factor
    max_delay: float = 8.0         # cap on a single backoff
    jitter: float = 0.5            # +/- fraction applied to each delay
    deadline: float = 20.0         # total budget incl. attempts + sleeps
    seed: int = 42

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < 0 or self.deadline <= 0:
            raise ValueError("delays must be >= 0 and deadline > 0")
        if not 0.0 <= self.jitter <= 1.0:
            raise ValueError("jitter must be in [0, 1]")
        self._rng = random.Random(self.seed)

    def delay_for(self, retry_index: int) -> float:
        """Backoff before retry number `retry_index` (1-based), with jitter.
        Jitter spreads retries from many clients so they do not all hit
        the recovering service in the same instant."""
        raw = min(self.max_delay, self.base_delay * self.multiplier ** (retry_index - 1))
        spread = raw * self.jitter
        return max(0.0, raw + self._rng.uniform(-spread, spread))


class CircuitBreaker:
    """Fail fast while a dependency is down.

    closed    -- calls pass; consecutive failures are counted.
    open      -- calls are rejected immediately for `reset_timeout`.
    half-open -- after the cooldown, a single probe call is allowed;
                 success closes the breaker, failure re-opens it.
    """

    def __init__(self, failure_threshold: int = 5, reset_timeout: float = 10.0,
                 clock: FakeClock | None = None) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.clock = clock or FakeClock()
        self.state = "closed"
        self.consecutive_failures = 0
        self.opened_at: float | None = None
        self.rejected = 0
        self.times_opened = 0

    def _refresh(self) -> None:
        if (self.state == "open" and self.opened_at is not None
                and self.clock.now - self.opened_at >= self.reset_timeout):
            self.state = "half-open"

    def allow(self) -> bool:
        self._refresh()
        if self.state == "open":
            self.rejected += 1
            return False
        return True

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.state = "closed"
        self.opened_at = None

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.state == "half-open" or self.consecutive_failures >= self.failure_threshold:
            if self.state != "open":
                self.times_opened += 1
            self.state = "open"
            self.opened_at = self.clock.now


@dataclass
class Attempt:
    index: int
    started_at: float
    outcome: str            # success | transient | permanent | rejected | fallback
    delay_after: float = 0.0


@dataclass
class Result:
    value: object
    attempts: list[Attempt] = field(default_factory=list)
    used_fallback: bool = False
    from_cache: bool = False

    @property
    def calls_made(self) -> int:
        return sum(1 for a in self.attempts if a.outcome in ("success", "transient", "permanent"))


def execute(fn, *, policy: RetryPolicy | None = None,
            breaker: CircuitBreaker | None = None,
            clock: FakeClock | None = None,
            fallback=None, idempotent: bool = True,
            idempotency_key: str | None = None,
            cache: dict | None = None) -> Result:
    """Run `fn()` with retries, breaker protection and optional fallback.

    - Only TransientError is retried; PermanentError propagates at once.
    - A non-idempotent call is never retried without an idempotency key.
    - With a key + cache, a repeat call returns the cached result and
      does not execute `fn` again.
    - If every attempt fails (or the breaker is open) and `fallback` is
      given, its value is returned with used_fallback=True so callers
      can label it as degraded instead of mistaking it for fresh data.
    """
    policy = policy or RetryPolicy()
    clock = clock or (breaker.clock if breaker else FakeClock())

    if not idempotent and policy.max_attempts > 1 and idempotency_key is None:
        raise NonIdempotentRetryError(
            "refusing to retry a non-idempotent call without an idempotency key")
    if idempotency_key is not None and cache is not None and idempotency_key in cache:
        return Result(value=cache[idempotency_key], from_cache=True)

    started = clock.now
    attempts: list[Attempt] = []
    last_error: Exception | None = None

    for index in range(1, policy.max_attempts + 1):
        if breaker is not None and not breaker.allow():
            attempts.append(Attempt(index, clock.now, "rejected"))
            last_error = CircuitOpenError("circuit breaker is open")
            break
        attempt_start = clock.now
        try:
            value = fn()
        except PermanentError:
            attempts.append(Attempt(index, attempt_start, "permanent"))
            # A 4xx is the caller's fault, not the dependency's health:
            # it does not count toward the breaker.
            raise
        except TransientError as exc:
            attempts.append(Attempt(index, attempt_start, "transient"))
            last_error = exc
            # The breaker judges whole requests, not attempts: counting
            # attempts would trip it on ordinary flakiness that retries
            # are about to absorb.
            if index == policy.max_attempts:
                break
            delay = policy.delay_for(index)
            # Deadline budget: never sleep past the point where the task
            # has already given up waiting.
            if clock.now + delay - started > policy.deadline:
                break
            attempts[-1].delay_after = delay
            clock.sleep(delay)
        else:
            attempts.append(Attempt(index, attempt_start, "success"))
            if breaker is not None:
                breaker.record_success()
            if idempotency_key is not None and cache is not None:
                cache[idempotency_key] = value
            return Result(value=value, attempts=attempts)

    if breaker is not None and not isinstance(last_error, CircuitOpenError):
        breaker.record_failure()
    if fallback is not None:
        attempts.append(Attempt(len(attempts) + 1, clock.now, "fallback"))
        return Result(value=fallback(), attempts=attempts, used_fallback=True)
    assert last_error is not None
    raise last_error


class FlakyService:
    """Seeded synthetic dependency: each call takes `latency` virtual
    seconds, fails with probability `failure_rate`, and fails always
    inside outage windows [(start, end), ...] on the shared clock."""

    def __init__(self, clock: FakeClock, failure_rate: float = 0.3,
                 latency: float = 0.2, outages: list[tuple[float, float]] | None = None,
                 seed: int = 7) -> None:
        self.clock = clock
        self.failure_rate = failure_rate
        self.latency = latency
        self.outages = outages or []
        self._rng = random.Random(seed)
        self.calls = 0

    def call(self) -> str:
        self.calls += 1
        self.clock.sleep(self.latency)
        in_outage = any(s <= self.clock.now < e for s, e in self.outages)
        if in_outage or self._rng.random() < self.failure_rate:
            raise TransientError("503 from synthetic service")
        return "ok"


def run_strategy(name: str, tasks: int, seed: int) -> dict:
    """Run `tasks` sequential agent tasks against a fresh, identically
    seeded flaky service (30% random failures, one 60s outage starting
    at t=100) under one recovery strategy."""
    # Tasks arrive at a fixed rate (one every 0.5 virtual seconds) and
    # run concurrently, as async agent workers would: each task gets its
    # own clock starting at its arrival, so a backing-off task does not
    # block the queue behind it. Every strategy faces the same cohort
    # during the outage. The breaker is shared state, judged in arrival
    # order -- an approximation of concurrent access, stated honestly.
    arrival_interval = 0.5
    base_clock = FakeClock()
    service = FlakyService(base_clock, failure_rate=0.3, latency=0.2,
                           outages=[(100.0, 160.0)], seed=seed)
    breaker = CircuitBreaker(failure_threshold=5, reset_timeout=10.0, clock=base_clock)
    successes = fallbacks = 0
    latencies: list[float] = []
    last_completion = 0.0

    for i in range(tasks):
        arrival = i * arrival_interval
        clock = FakeClock(arrival)
        service.clock = clock
        breaker.clock = clock
        task_start = arrival
        try:
            if name == "no-retry":
                result = execute(service.call, clock=clock,
                                 policy=RetryPolicy(max_attempts=1, seed=seed))
            elif name == "naive-retry":
                # 4 attempts back-to-back, no backoff, no breaker.
                result = execute(service.call, clock=clock,
                                 policy=RetryPolicy(max_attempts=4, base_delay=0.0,
                                                    jitter=0.0, deadline=1e9, seed=seed))
            elif name == "harness":
                result = execute(service.call, clock=clock, breaker=breaker,
                                 policy=RetryPolicy(max_attempts=4, base_delay=0.5,
                                                    multiplier=2.0, max_delay=8.0,
                                                    jitter=0.5, deadline=20.0, seed=seed),
                                 fallback=lambda: "cached-value")
            else:
                raise ValueError(f"unknown strategy {name!r}")
        except TransientError:
            pass
        else:
            if result.used_fallback:
                fallbacks += 1
            else:
                successes += 1
        latencies.append(clock.now - task_start)
        last_completion = max(last_completion, clock.now)

    latencies.sort()
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
    return {
        "strategy": name,
        "tasks": tasks,
        "success_rate": round(successes / tasks, 4),
        "fallback_rate": round(fallbacks / tasks, 4),
        "service_calls": service.calls,
        "calls_per_task": round(service.calls / tasks, 3),
        "mean_latency_s": round(statistics.mean(latencies), 3),
        "p95_latency_s": round(p95, 3),
        "virtual_time_s": round(last_completion, 1),
        "breaker_rejections": breaker.rejected if name == "harness" else 0,
        "breaker_openings": breaker.times_opened if name == "harness" else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = [run_strategy(name, args.tasks, args.seed)
            for name in ("no-retry", "naive-retry", "harness")]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"Synthetic flaky service: 30% random failures, one 60s outage at t=100, "
          f"{args.tasks} tasks, seed {args.seed} (virtual clock, reproducible)")
    header = (f"{'strategy':<14}{'success':>9}{'fallback':>10}{'calls':>8}"
              f"{'calls/task':>12}{'mean s':>9}{'p95 s':>8}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['strategy']:<14}{r['success_rate']:>9.1%}{r['fallback_rate']:>10.1%}"
              f"{r['service_calls']:>8}{r['calls_per_task']:>12}"
              f"{r['mean_latency_s']:>9}{r['p95_latency_s']:>8}")
    h = rows[-1]
    print(f"\nharness breaker: opened {h['breaker_openings']}x, "
          f"rejected {h['breaker_rejections']} calls fail-fast during the outage "
          f"instead of hitting the dead service.")


if __name__ == "__main__":
    main()
