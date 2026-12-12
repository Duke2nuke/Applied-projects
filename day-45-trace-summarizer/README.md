# Day 45 — trace-summarizer: Span-Log Summarizer for LLM Agents (Day C: community / open-source)

A stdlib-only CLI that turns a JSONL span log — the kind OpenTelemetry
exporters, LangSmith, or a hand-rolled agent logger produce — into a
one-screen latency and error report, plus integrity checks on the trace
data itself.

## Why anyone would use this

Observability/tracing is now the #2 skill named in AI Agent Engineer job
ads — 42% of 340 agent-engineer postings (AgenticCareers, 6 Dec 2026),
ahead of RAG (38%) and evals (35%). But when you actually add tracing to
a small agent, the next problem is mundane: you have a `.jsonl` file full
of spans and no quick way to answer "which operation is slow, which
traces failed, and is my trace data even well-formed?" The heavy tools
(Jaeger, Grafana Tempo, Arize Phoenix) need a server; this is one Python
file, zero dependencies, runnable on a laptop or as a CI gate.

## Who would use it

- Anyone building an LLM agent or RAG pipeline who logs spans to JSONL
  and wants a fast answer without standing up a tracing backend.
- Open-source contributors who want to check a trace export before
  sharing it, or gate a test run on "no error spans, no broken traces".

## What it does

    python trace_summarize.py examples/agent-run.jsonl
    python trace_summarize.py traces.jsonl --json
    python trace_summarize.py traces.jsonl --operation llm.call
    python trace_summarize.py traces.jsonl --errors-only --top 10

Input: one span per JSON line, OpenTelemetry-style:

    {"trace_id": "t1", "span_id": "s1", "parent_span_id": null,
     "name": "llm.call", "service": "agent",
     "start_ms": 0, "end_ms": 1420, "status": "ok"}

A span may carry `duration_ms` instead of `start_ms`/`end_ms`. `status`
is `ok` / `error` / `unset` (case-insensitive; `ERROR`, `failed` also
accepted). Extra fields such as `attributes` are accepted and kept in
`--json` output.

Output:

- Overview: trace count, span count, error-span count and rate.
- Per-operation latency table: count, mean, p50, p95, max, error count —
  sorted by p95, so the slowest operation is on top.
- Slowest traces (top N, default 5), with span count and error flag.
- Integrity checks: malformed JSON lines, missing fields, negative
  durations, unknown statuses, duplicate span ids, orphan spans (parent
  not found), and traces with no root span.

Exit codes: `0` = clean report; `1` = report produced but error spans
or integrity problems were found (use it as a CI gate);
`2` = unusable input (file missing, no valid spans).

## Results — actually run

On the included synthetic example (`examples/agent-run.jsonl`: 3 traces,
12 spans from a fake agent run — LLM calls, RAG retrieval, one tool
search that timed out, one orphaned cache span):

    Traces: 3   Spans: 12   Error spans: 1 (8.3%)

    Per-operation latency (ms)
    operation                      n     mean      p50      p95      max  err
    agent.run                      3   2566.7   2600.0   4200.0   4200.0    0
    llm.call                       5   1130.0   1150.0   1500.0   1500.0    0
    tool.search                    1    780.0    780.0    780.0    780.0    1
    rag.retrieve                   2    550.0    480.0    620.0    620.0    0
    tool.cache                     1    120.0    120.0    120.0    120.0    0

    Slowest traces (top 5)
      trace-a: 4200.0 ms, 6 spans, 1 errors  <-- has errors
      trace-b: 2600.0 ms, 3 spans, 0 errors
      trace-c: 900.0 ms, 3 spans, 0 errors

    Integrity problems (1)
      ! orphan span 'c-2' (tool.cache) in trace 'trace-c': parent 'c-missing' not found

Exit code 1, as designed — the one error span and the one orphan are
real findings in the demo data, not noise. The full output is saved in
`example_report.txt`. Tests: **28/28 passing** (`python -m unittest
test_trace_summarize -v`), including the exact per-operation numbers
above, so the report is independently re-checked, not just printed once.

## How to run it

Requires Python 3.9+, no dependencies:

    python trace_summarize.py <spans.jsonl> [--top N] [--operation NAME]
                                            [--errors-only] [--json]

To run the tests:

    python -m unittest test_trace_summarize -v

## Limits

- Percentiles use the nearest-rank method; with very few spans per
  operation (n = 1–2) p50/p95 are just the observed values, not estimates.
- Slowest-trace time is the root span's duration when a root exists,
  otherwise the sum of the trace's spans — a fallback for broken traces,
  not a precise wall-clock measure.
- It reads spans already exported to JSONL; it does not collect traces
  itself and does not speak the OTLP protocol — point your existing
  exporter at a file, or log spans as JSON lines.
- No sampling, no time-window filtering, no span-attribute analysis yet;
  those are the obvious next features (see Contributing).

## 2-minute explainer

**Problem:** once you add tracing to an agent, you get a JSONL file of
spans and no quick way to read it — which operation is slow, which traces
failed, and is the trace data itself broken?

**Approach:** a single stdlib-only Python CLI. It parses each line into a
validated span (duration from `duration_ms` or `start_ms`/`end_ms`,
status normalised to ok/error/unset), groups spans by trace and by
operation, computes nearest-rank p50/p95 latency per operation, ranks
traces by root-span duration, and runs integrity checks — malformed
lines, missing fields, negative durations, duplicate span ids, orphan
spans, traces with no root.

**Results:** on a synthetic 3-trace, 12-span agent run it reports
`llm.call` as the dominant cost (mean 1130 ms, p95 1500 ms over 5 calls),
flags the single failed `tool.search` (780 ms timeout, 8.3% error rate),
and catches one orphan span whose parent id does not exist. Exit code 1
surfaces both findings for CI. 28 unit tests pass, including the exact
numbers in the report.

**Limits:** nearest-rank percentiles are rough on tiny samples; trace
totals fall back to summed spans when no root exists; it summarises
exported JSONL only and does not collect traces over OTLP.

## Contributing

MIT licensed — see `LICENSE`. Issues and pull requests welcome. Good
first contributions: time-window filtering (`--since` / `--until`),
per-attribute breakdowns (e.g. latency by model), OTLP JSON import,
and a `--watch` mode for live log files. Please add a test for any new
check or statistic, and keep the tool stdlib-only.
