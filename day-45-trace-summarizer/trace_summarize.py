#!/usr/bin/env python3
"""trace-summarize: turn JSONL span logs into a latency / error report.

Reads one span per line (OpenTelemetry-style JSON), e.g.::

    {"trace_id": "t1", "span_id": "s1", "parent_span_id": null,
     "name": "llm.call", "service": "agent",
     "start_ms": 0, "end_ms": 1420, "status": "ok"}

A span may carry ``duration_ms`` instead of ``start_ms``/``end_ms``.
``status`` is ``ok`` / ``error`` / ``unset`` (case-insensitive; ``ERROR``
and ``OK`` also accepted). Extra fields such as ``attributes`` are kept
for the JSON output but not required.

Output: an overview (traces, spans, error rate), a per-operation
latency table (count, mean, p50, p95, max, errors), the slowest traces,
and an integrity section (malformed lines, missing fields, negative
durations, duplicate span ids, orphan spans, traces with no root).

Exit codes: 0 = report produced, no errors or integrity problems;
1 = report produced but error spans or integrity problems were found
(useful as a CI gate); 2 = unusable input (file missing, no valid spans).

Stdlib only. Python 3.9+.
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict

REQUIRED_FIELDS = ("trace_id", "span_id", "name")
OK_STATUSES = {"ok", "unset", "success"}
ERROR_STATUSES = {"error", "failed", "failure"}


class Span:
    """One validated span."""

    __slots__ = ("trace_id", "span_id", "parent_span_id", "name",
                 "service", "duration_ms", "status", "attributes")

    def __init__(self, trace_id, span_id, parent_span_id, name,
                 service, duration_ms, status, attributes):
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.name = name
        self.service = service
        self.duration_ms = duration_ms
        self.status = status
        self.attributes = attributes

    @property
    def is_error(self):
        return self.status == "error"


def parse_line(line, lineno, problems):
    """Parse one JSONL line into a Span, or None (recording the problem)."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        problems.append(f"line {lineno}: malformed JSON ({exc.msg})")
        return None
    if not isinstance(obj, dict):
        problems.append(f"line {lineno}: not a JSON object")
        return None

    missing = [f for f in REQUIRED_FIELDS
               if f not in obj or obj[f] in (None, "")]
    if missing:
        problems.append(
            f"line {lineno}: missing field(s): {', '.join(missing)}")
        return None

    duration = None
    if "duration_ms" in obj and obj["duration_ms"] is not None:
        duration = obj["duration_ms"]
    elif "start_ms" in obj and "end_ms" in obj:
        try:
            duration = obj["end_ms"] - obj["start_ms"]
        except TypeError:
            problems.append(
                f"line {lineno}: start_ms/end_ms must be numbers")
            return None
    else:
        problems.append(
            f"line {lineno}: need duration_ms or start_ms + end_ms")
        return None
    if not isinstance(duration, (int, float)) or isinstance(duration, bool):
        problems.append(f"line {lineno}: duration_ms must be a number")
        return None
    if duration < 0:
        problems.append(f"line {lineno}: negative duration ({duration} ms)")
        return None

    status = str(obj.get("status", "unset")).strip().lower()
    if status in OK_STATUSES:
        status = "ok" if status != "unset" else "unset"
    elif status in ERROR_STATUSES:
        status = "error"
    else:
        problems.append(
            f"line {lineno}: unknown status {obj.get('status')!r}")
        return None

    return Span(
        trace_id=str(obj["trace_id"]),
        span_id=str(obj["span_id"]),
        parent_span_id=(str(obj["parent_span_id"])
                        if obj.get("parent_span_id") not in (None, "")
                        else None),
        name=str(obj["name"]),
        service=str(obj.get("service", "")) or None,
        duration_ms=float(duration),
        status=status,
        attributes=obj.get("attributes") if isinstance(
            obj.get("attributes"), dict) else {},
    )


def load_spans(path):
    """Return (spans, problems). Problems are strings; spans are valid."""
    spans, problems = [], []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            span = parse_line(line, lineno, problems)
            if span is not None:
                spans.append(span)
    return spans, problems


def percentile(sorted_values, pct):
    """Nearest-rank percentile; pct in [0, 100]."""
    if not sorted_values:
        return 0.0
    rank = math.ceil(pct / 100.0 * len(sorted_values))
    return sorted_values[max(0, min(rank, len(sorted_values)) - 1)]


def analyse(spans, problems):
    """Build the full report dict from validated spans + parse problems."""
    traces = defaultdict(list)
    for span in spans:
        traces[span.trace_id].append(span)

    integrity = list(problems)
    seen_ids = {}
    for span in spans:
        key = (span.trace_id, span.span_id)
        if key in seen_ids:
            integrity.append(
                f"duplicate span_id {span.span_id!r} in trace "
                f"{span.trace_id!r}")
        else:
            seen_ids[key] = span

    # Orphans + traces with no root.
    for trace_id, tspans in traces.items():
        ids = {s.span_id for s in tspans}
        roots = [s for s in tspans if s.parent_span_id is None]
        if not roots:
            integrity.append(
                f"trace {trace_id!r}: no root span (every span has a parent)")
        for span in tspans:
            if (span.parent_span_id is not None
                    and span.parent_span_id not in ids):
                integrity.append(
                    f"orphan span {span.span_id!r} ({span.name}) in trace "
                    f"{trace_id!r}: parent {span.parent_span_id!r} not found")

    # Per-operation stats.
    by_op = defaultdict(list)
    for span in spans:
        by_op[span.name].append(span)
    operations = []
    for name, op_spans in by_op.items():
        durations = sorted(s.duration_ms for s in op_spans)
        errors = sum(1 for s in op_spans if s.is_error)
        operations.append({
            "name": name,
            "count": len(op_spans),
            "mean_ms": round(sum(durations) / len(durations), 1),
            "p50_ms": round(percentile(durations, 50), 1),
            "p95_ms": round(percentile(durations, 95), 1),
            "max_ms": round(durations[-1], 1),
            "errors": errors,
            "error_rate": round(errors / len(op_spans), 3),
        })
    operations.sort(key=lambda o: (-o["p95_ms"], o["name"]))

    # Slowest traces: root duration if a root exists, else span coverage.
    trace_rows = []
    for trace_id, tspans in traces.items():
        roots = [s for s in tspans if s.parent_span_id is None]
        if roots:
            total = max(s.duration_ms for s in roots)
        else:
            total = sum(s.duration_ms for s in tspans)
        trace_rows.append({
            "trace_id": trace_id,
            "spans": len(tspans),
            "total_ms": round(total, 1),
            "errors": sum(1 for s in tspans if s.is_error),
        })
    trace_rows.sort(key=lambda t: -t["total_ms"])

    total_errors = sum(1 for s in spans if s.is_error)
    return {
        "traces": len(traces),
        "spans": len(spans),
        "error_spans": total_errors,
        "error_rate": round(total_errors / len(spans), 3) if spans else 0.0,
        "operations": operations,
        "slowest_traces": trace_rows,
        "integrity_problems": integrity,
    }


def format_text(report, top, errors_only):
    lines = []
    lines.append(f"Traces: {report['traces']}   Spans: {report['spans']}   "
                 f"Error spans: {report['error_spans']} "
                 f"({report['error_rate'] * 100:.1f}%)")
    lines.append("")
    lines.append("Per-operation latency (ms)")
    lines.append(f"{'operation':<28} {'n':>3} {'mean':>8} {'p50':>8} "
                 f"{'p95':>8} {'max':>8} {'err':>4}")
    for op in report["operations"]:
        lines.append(f"{op['name']:<28} {op['count']:>3} "
                     f"{op['mean_ms']:>8.1f} {op['p50_ms']:>8.1f} "
                     f"{op['p95_ms']:>8.1f} {op['max_ms']:>8.1f} "
                     f"{op['errors']:>4}")
    lines.append("")
    lines.append(f"Slowest traces (top {top})")
    shown = 0
    for trace in report["slowest_traces"]:
        if errors_only and trace["errors"] == 0:
            continue
        flag = "  <-- has errors" if trace["errors"] else ""
        lines.append(f"  {trace['trace_id']}: {trace['total_ms']:.1f} ms, "
                     f"{trace['spans']} spans, "
                     f"{trace['errors']} errors{flag}")
        shown += 1
        if shown >= top:
            break
    if shown == 0:
        lines.append("  (none match the filter)")
    lines.append("")
    problems = report["integrity_problems"]
    if problems:
        lines.append(f"Integrity problems ({len(problems)})")
        for problem in problems:
            lines.append(f"  ! {problem}")
    else:
        lines.append("Integrity: no problems found")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarise JSONL span logs: per-operation latency, "
                    "slowest traces, error rate, integrity checks.")
    parser.add_argument("file", help="JSONL file with one span per line")
    parser.add_argument("--top", type=int, default=5,
                        help="slowest traces to show (default 5)")
    parser.add_argument("--operation",
                        help="only show this operation in the latency table")
    parser.add_argument("--errors-only", action="store_true",
                        help="only list traces that contain error spans")
    parser.add_argument("--json", action="store_true",
                        help="print the full report as JSON")
    args = parser.parse_args(argv)

    try:
        spans, problems = load_spans(args.file)
    except FileNotFoundError:
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: cannot read {args.file}: {exc}", file=sys.stderr)
        return 2
    if not spans:
        print("error: no valid spans found in input", file=sys.stderr)
        for problem in problems:
            print(f"  ! {problem}", file=sys.stderr)
        return 2

    if args.operation:
        # Integrity is checked on the full file first (filtering would
        # orphan every child whose parent was filtered out); the flag
        # only narrows the latency table.
        report = analyse(spans, problems)
        report["operations"] = [op for op in report["operations"]
                                if op["name"] == args.operation]
        if not report["operations"]:
            print(f"error: no spans with operation {args.operation!r}",
                  file=sys.stderr)
            return 2
    else:
        report = analyse(spans, problems)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_text(report, top=args.top,
                          errors_only=args.errors_only), end="")

    has_problems = bool(report["error_spans"]
                        or report["integrity_problems"])
    return 1 if has_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
