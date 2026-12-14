"""Tests for harness_recovery. Run: python3 -m pytest test_harness_recovery.py
or plain: python3 test_harness_recovery.py"""

import harness_recovery as hr


def flaky(failures_before_success):
    state = {"n": 0}

    def fn():
        state["n"] += 1
        if state["n"] <= failures_before_success:
            raise hr.TransientError("boom")
        return "ok"

    return fn, state


# --- retry policy -------------------------------------------------------

def test_backoff_grows_and_caps():
    p = hr.RetryPolicy(base_delay=1.0, multiplier=2.0, max_delay=5.0, jitter=0.0)
    assert [p.delay_for(i) for i in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 5.0]


def test_jitter_stays_in_bounds_and_is_seeded():
    a = hr.RetryPolicy(base_delay=2.0, jitter=0.5, seed=1)
    b = hr.RetryPolicy(base_delay=2.0, jitter=0.5, seed=1)
    delays_a = [a.delay_for(1) for _ in range(20)]
    delays_b = [b.delay_for(1) for _ in range(20)]
    assert delays_a == delays_b                      # reproducible
    assert all(1.0 <= d <= 3.0 for d in delays_a)    # 2.0 +/- 50%
    assert len(set(delays_a)) > 1                    # actually jittered


def test_policy_validation():
    for kwargs in ({"max_attempts": 0}, {"jitter": 2.0}, {"deadline": 0}):
        try:
            hr.RetryPolicy(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted bad policy {kwargs}")


# --- execute: retries ---------------------------------------------------

def test_success_after_retries_records_trace():
    fn, state = flaky(2)
    clock = hr.FakeClock()
    result = hr.execute(fn, clock=clock,
                        policy=hr.RetryPolicy(max_attempts=4, base_delay=1.0, jitter=0.0))
    assert result.value == "ok"
    assert state["n"] == 3
    assert [a.outcome for a in result.attempts] == ["transient", "transient", "success"]
    assert clock.now == 1.0 + 2.0  # slept exactly the two backoffs


def test_permanent_error_is_not_retried():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise hr.PermanentError("400 bad request")

    try:
        hr.execute(fn, policy=hr.RetryPolicy(max_attempts=5))
    except hr.PermanentError:
        pass
    else:
        raise AssertionError("permanent error swallowed")
    assert calls["n"] == 1


def test_exhausted_retries_raise_without_fallback():
    fn, _ = flaky(99)
    try:
        hr.execute(fn, clock=hr.FakeClock(),
                   policy=hr.RetryPolicy(max_attempts=3, base_delay=0.1, jitter=0.0))
    except hr.TransientError:
        pass
    else:
        raise AssertionError("should have raised")


def test_deadline_budget_stops_sleeping():
    fn, state = flaky(99)
    clock = hr.FakeClock()
    try:
        hr.execute(fn, clock=clock,
                   policy=hr.RetryPolicy(max_attempts=10, base_delay=4.0,
                                         multiplier=2.0, jitter=0.0, deadline=10.0))
    except hr.TransientError:
        pass
    # attempts at t=0, sleep 4, attempt, sleep 8 would end at 12 > 10: stop.
    assert state["n"] == 2
    assert clock.now == 4.0


def test_fallback_is_labelled():
    fn, _ = flaky(99)
    result = hr.execute(fn, clock=hr.FakeClock(),
                        policy=hr.RetryPolicy(max_attempts=2, base_delay=0.1, jitter=0.0),
                        fallback=lambda: "cached")
    assert result.value == "cached"
    assert result.used_fallback is True
    assert result.attempts[-1].outcome == "fallback"


# --- idempotency --------------------------------------------------------

def test_non_idempotent_retry_refused_without_key():
    fn, state = flaky(0)
    try:
        hr.execute(fn, policy=hr.RetryPolicy(max_attempts=3), idempotent=False)
    except hr.NonIdempotentRetryError:
        pass
    else:
        raise AssertionError("retried a non-idempotent call blindly")
    assert state["n"] == 0  # refused before executing at all


def test_non_idempotent_single_attempt_allowed():
    fn, _ = flaky(0)
    result = hr.execute(fn, policy=hr.RetryPolicy(max_attempts=1), idempotent=False)
    assert result.value == "ok"


def test_idempotency_key_dedupes_repeat_call():
    fn, state = flaky(1)  # fails once, then succeeds
    cache = {}
    policy = hr.RetryPolicy(max_attempts=3, base_delay=0.1, jitter=0.0)
    first = hr.execute(fn, clock=hr.FakeClock(), policy=policy, idempotent=False,
                       idempotency_key="refund-123", cache=cache)
    second = hr.execute(fn, clock=hr.FakeClock(), policy=policy, idempotent=False,
                        idempotency_key="refund-123", cache=cache)
    assert first.value == second.value == "ok"
    assert second.from_cache is True
    assert state["n"] == 2  # 1 failure + 1 success; repeat never executed


# --- circuit breaker ----------------------------------------------------

def test_breaker_opens_after_threshold_and_rejects():
    clock = hr.FakeClock()
    breaker = hr.CircuitBreaker(failure_threshold=3, reset_timeout=10.0, clock=clock)
    fn, state = flaky(99)
    for _ in range(3):
        try:
            hr.execute(fn, clock=clock, breaker=breaker,
                       policy=hr.RetryPolicy(max_attempts=1))
        except hr.TransientError:
            pass
    assert breaker.state == "open"
    result = hr.execute(fn, clock=clock, breaker=breaker,
                        policy=hr.RetryPolicy(max_attempts=1),
                        fallback=lambda: "cached")
    assert result.used_fallback is True
    assert result.attempts[0].outcome == "rejected"
    assert state["n"] == 3  # 4th call never reached the service
    assert breaker.rejected == 1


def test_breaker_half_open_probe_closes_on_success():
    clock = hr.FakeClock()
    breaker = hr.CircuitBreaker(failure_threshold=2, reset_timeout=10.0, clock=clock)
    fn, _ = flaky(2)  # fails twice (opens breaker), then would succeed
    for _ in range(2):
        try:
            hr.execute(fn, clock=clock, breaker=breaker,
                       policy=hr.RetryPolicy(max_attempts=1))
        except hr.TransientError:
            pass
    assert breaker.state == "open"
    clock.sleep(10.0)  # cooldown elapsed -> half-open probe allowed
    result = hr.execute(fn, clock=clock, breaker=breaker,
                        policy=hr.RetryPolicy(max_attempts=1))
    assert result.value == "ok"
    assert breaker.state == "closed"
    assert breaker.consecutive_failures == 0


def test_breaker_half_open_probe_failure_reopens():
    clock = hr.FakeClock()
    breaker = hr.CircuitBreaker(failure_threshold=1, reset_timeout=5.0, clock=clock)
    fn, _ = flaky(99)
    for expected_openings in (1, 2):
        try:
            hr.execute(fn, clock=clock, breaker=breaker,
                       policy=hr.RetryPolicy(max_attempts=1))
        except hr.TransientError:
            pass
        assert breaker.state == "open"
        assert breaker.times_opened == expected_openings
        clock.sleep(5.0)


def test_success_resets_failure_count():
    breaker = hr.CircuitBreaker(failure_threshold=3)
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state == "closed"  # never 3 in a row


# --- simulation ---------------------------------------------------------

def test_simulation_is_deterministic():
    assert hr.run_strategy("harness", 200, seed=42) == hr.run_strategy("harness", 200, seed=42)


def test_harness_beats_naive_on_calls_and_no_retry_on_success():
    rows = {name: hr.run_strategy(name, 500, seed=42)
            for name in ("no-retry", "naive-retry", "harness")}
    # Retrying at all lifts success far above the 70% single-shot rate.
    assert rows["harness"]["success_rate"] > rows["no-retry"]["success_rate"] + 0.15
    # The breaker + backoff waste fewer calls on the dead service than
    # naive immediate retries during the outage.
    assert rows["harness"]["service_calls"] < rows["naive-retry"]["service_calls"]
    # Every harness task ends in success or labelled fallback, never a crash.
    assert rows["harness"]["success_rate"] + rows["harness"]["fallback_rate"] == 1.0
    assert rows["harness"]["breaker_rejections"] > 0


def test_unknown_strategy_rejected():
    try:
        hr.run_strategy("yolo", 10, seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted unknown strategy")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)}/{len(tests)} tests passing")
