"""Tests for trace_summarize.py — run with: python -m unittest test_trace_summarize -v"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_summarize as ts

EXAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "examples", "agent-run.jsonl")
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "trace_summarize.py")


def make_span(**overrides):
    base = {"trace_id": "t1", "span_id": "s1", "parent_span_id": None,
            "name": "llm.call", "start_ms": 0, "end_ms": 100,
            "status": "ok"}
    base.update(overrides)
    return base


def parse_obj(obj, lineno=1):
    problems = []
    span = ts.parse_line(json.dumps(obj), lineno, problems)
    return span, problems


class TestParseLine(unittest.TestCase):
    def test_duration_ms_accepted(self):
        span, problems = parse_obj(make_span(duration_ms=250),
                                   )
        # start/end also present; duration_ms wins
        self.assertEqual(span.duration_ms, 250.0)
        self.assertEqual(problems, [])

    def test_start_end_duration(self):
        span, problems = parse_obj(make_span(start_ms=50, end_ms=175))
        self.assertEqual(span.duration_ms, 125.0)

    def test_duration_only_no_start_end(self):
        obj = make_span(duration_ms=42)
        del obj["start_ms"], obj["end_ms"]
        span, problems = parse_obj(obj)
        self.assertEqual(span.duration_ms, 42.0)

    def test_missing_name_rejected(self):
        obj = make_span()
        del obj["name"]
        span, problems = parse_obj(obj)
        self.assertIsNone(span)
        self.assertTrue(any("missing field" in p for p in problems))

    def test_missing_duration_rejected(self):
        obj = make_span()
        del obj["start_ms"], obj["end_ms"]
        span, problems = parse_obj(obj)
        self.assertIsNone(span)
        self.assertTrue(any("duration_ms" in p for p in problems))

    def test_negative_duration_rejected(self):
        span, problems = parse_obj(make_span(start_ms=100, end_ms=50))
        self.assertIsNone(span)
        self.assertTrue(any("negative duration" in p for p in problems))

    def test_malformed_json_rejected(self):
        problems = []
        span = ts.parse_line("{not json", 7, problems)
        self.assertIsNone(span)
        self.assertTrue(any("line 7" in p for p in problems))

    def test_non_object_rejected(self):
        problems = []
        span = ts.parse_line("[1, 2]", 3, problems)
        self.assertIsNone(span)

    def test_error_status_normalised(self):
        span, _ = parse_obj(make_span(status="ERROR"))
        self.assertTrue(span.is_error)
        span, _ = parse_obj(make_span(status="failed"))
        self.assertTrue(span.is_error)

    def test_unknown_status_rejected(self):
        span, problems = parse_obj(make_span(status="weird"))
        self.assertIsNone(span)
        self.assertTrue(any("unknown status" in p for p in problems))

    def test_unset_status_kept(self):
        span, _ = parse_obj(make_span(status="unset"))
        self.assertEqual(span.status, "unset")
        self.assertFalse(span.is_error)


class TestPercentile(unittest.TestCase):
    def test_p50_and_p95(self):
        values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        self.assertEqual(ts.percentile(values, 50), 50)
        self.assertEqual(ts.percentile(values, 95), 100)
        self.assertEqual(ts.percentile(values, 100), 100)

    def test_single_value(self):
        self.assertEqual(ts.percentile([7], 50), 7)

    def test_empty(self):
        self.assertEqual(ts.percentile([], 50), 0.0)


class TestAnalyse(unittest.TestCase):
    def _spans(self):
        spans, problems = ts.load_spans(EXAMPLE)
        return spans, problems

    def test_example_loads_cleanly(self):
        spans, problems = self._spans()
        self.assertEqual(len(spans), 12)
        self.assertEqual(problems, [])

    def test_example_counts(self):
        spans, problems = self._spans()
        report = ts.analyse(spans, problems)
        self.assertEqual(report["traces"], 3)
        self.assertEqual(report["spans"], 12)
        self.assertEqual(report["error_spans"], 1)
        self.assertAlmostEqual(report["error_rate"], 0.083, places=3)

    def test_example_per_operation(self):
        spans, problems = self._spans()
        report = ts.analyse(spans, problems)
        by_name = {op["name"]: op for op in report["operations"]}
        llm = by_name["llm.call"]
        self.assertEqual(llm["count"], 5)
        self.assertEqual(llm["mean_ms"], 1130.0)
        self.assertEqual(llm["p50_ms"], 1150.0)
        self.assertEqual(llm["p95_ms"], 1500.0)
        self.assertEqual(llm["max_ms"], 1500.0)
        self.assertEqual(llm["errors"], 0)
        self.assertEqual(by_name["tool.search"]["errors"], 1)

    def test_example_slowest_trace(self):
        spans, problems = self._spans()
        report = ts.analyse(spans, problems)
        slowest = report["slowest_traces"][0]
        self.assertEqual(slowest["trace_id"], "trace-a")
        self.assertEqual(slowest["total_ms"], 4200.0)
        self.assertEqual(slowest["errors"], 1)

    def test_orphan_detected(self):
        spans, problems = self._spans()
        report = ts.analyse(spans, problems)
        self.assertEqual(len(report["integrity_problems"]), 1)
        self.assertIn("orphan", report["integrity_problems"][0])
        self.assertIn("c-missing", report["integrity_problems"][0])

    def test_duplicate_span_id(self):
        s1 = ts.parse_line(json.dumps(make_span()), 1, [])
        s2 = ts.parse_line(json.dumps(make_span()), 2, [])
        report = ts.analyse([s1, s2], [])
        self.assertTrue(any("duplicate" in p
                            for p in report["integrity_problems"]))

    def test_no_root_trace(self):
        child = ts.parse_line(json.dumps(
            make_span(span_id="c1", parent_span_id="ghost")), 1, [])
        report = ts.analyse([child], [])
        self.assertTrue(any("no root" in p
                            for p in report["integrity_problems"]))


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, SCRIPT, *args],
                              capture_output=True, text=True)

    def test_example_exit_code_1(self):
        # 1 error span + 1 orphan integrity problem -> exit 1
        result = self.run_cli(EXAMPLE)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Traces: 3", result.stdout)
        self.assertIn("llm.call", result.stdout)
        self.assertIn("Integrity problems (1)", result.stdout)

    def test_clean_input_exit_0(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl",
                                         delete=False) as fh:
            fh.write(json.dumps(make_span()) + "\n")
            path = fh.name
        try:
            result = self.run_cli(path)
            self.assertEqual(result.returncode, 0)
            self.assertIn("no problems found", result.stdout)
        finally:
            os.unlink(path)

    def test_missing_file_exit_2(self):
        result = self.run_cli("/nonexistent/nope.jsonl")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not found", result.stderr)

    def test_empty_file_exit_2(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl",
                                         delete=False) as fh:
            path = fh.name
        try:
            result = self.run_cli(path)
            self.assertEqual(result.returncode, 2)
        finally:
            os.unlink(path)

    def test_json_output(self):
        result = self.run_cli(EXAMPLE, "--json")
        report = json.loads(result.stdout)
        self.assertEqual(report["traces"], 3)
        self.assertEqual(len(report["operations"]), 5)

    def test_operation_filter(self):
        # Exit 1: the file still contains an error span + orphan, even
        # though the filtered table only shows rag.retrieve.
        result = self.run_cli(EXAMPLE, "--operation", "rag.retrieve")
        self.assertEqual(result.returncode, 1)
        self.assertIn("rag.retrieve", result.stdout)
        self.assertNotIn("llm.call", result.stdout)

    def test_errors_only_lists_error_trace(self):
        result = self.run_cli(EXAMPLE, "--errors-only", "--top", "5")
        self.assertIn("trace-a", result.stdout)
        self.assertNotIn("trace-b", result.stdout)


if __name__ == "__main__":
    unittest.main()
