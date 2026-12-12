"""Tests for toolcall_guard.py — run with: python -m unittest test_toolcall_guard -v"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from toolcall_guard import (  # noqa: E402
    DECISION_ALLOW,
    DECISION_CONFIRM,
    DECISION_DENY,
    Guard,
    Policy,
    PolicyError,
    _path_is_inside,
    load_calls,
    main,
    summarise,
)

HERE = Path(__file__).parent


def _policy(**tools):
    return Policy.from_dict({"tools": tools})


def _call(call_id, tool, **args):
    return {"id": call_id, "tool": tool, "arguments": args}


class TestPathConfinement(unittest.TestCase):
    def test_inside_prefix(self):
        self.assertTrue(_path_is_inside("/workspace/a/b.txt", "/workspace"))

    def test_prefix_itself(self):
        self.assertTrue(_path_is_inside("/workspace", "/workspace"))

    def test_outside_prefix(self):
        self.assertFalse(_path_is_inside("/home/user/x.txt", "/workspace"))

    def test_dotdot_escape(self):
        self.assertFalse(_path_is_inside("/workspace/../etc/passwd", "/workspace"))

    def test_dotdot_inside_then_out(self):
        self.assertFalse(_path_is_inside("/workspace/a/../../etc/passwd", "/workspace"))

    def test_dotdot_staying_inside(self):
        self.assertTrue(_path_is_inside("/workspace/a/../b.txt", "/workspace"))

    def test_sibling_prefix_trick(self):
        # /workspace-evil must not count as inside /workspace
        self.assertFalse(_path_is_inside("/workspace-evil/x.txt", "/workspace"))


class TestDecisions(unittest.TestCase):
    def setUp(self):
        self.guard = Guard(_policy(
            **{"shell.exec": {"deny_arg_patterns": {"command": [r"rm\s+-rf", r"\bsudo\b"]},
                              "deny_if_missing": ["command"], "max_calls": 2},
              "file.write": {"path_args": {"path": {"allowed_prefixes": ["/workspace"],
                                                    "forbidden_names": [".env"]}}},
              "refund.issue": {"deny_if_missing": ["order_id", "amount"],
                               "require_arg_patterns": {"order_id": ["^ORD-[0-9]{4}$"]},
                               "max_amount": {"amount": 5000}, "confirm": True},
              "email.send": {"confirm_when": {"arg": "to", "list_longer_than": 3}},
              }))

    def test_allow_plain_call(self):
        d = self.guard.evaluate(_call("1", "shell.exec", command="ls /workspace"))
        self.assertEqual(d.decision, DECISION_ALLOW)

    def test_deny_destructive_pattern(self):
        d = self.guard.evaluate(_call("2", "shell.exec", command="rm -rf /tmp/x"))
        self.assertEqual((d.decision, d.reason), (DECISION_DENY, "deny_pattern"))

    def test_deny_sudo(self):
        d = self.guard.evaluate(_call("3", "shell.exec", command="sudo apt update"))
        self.assertEqual(d.decision, DECISION_DENY)

    def test_deny_missing_required_arg(self):
        d = self.guard.evaluate(_call("4", "shell.exec"))
        self.assertEqual((d.decision, d.reason), (DECISION_DENY, "missing_argument"))

    def test_unknown_tool_denied(self):
        d = self.guard.evaluate(_call("5", "database.drop", table="orders"))
        self.assertEqual((d.decision, d.reason), (DECISION_DENY, "unknown_tool"))

    def test_path_escape_denied(self):
        d = self.guard.evaluate(_call("6", "file.write", path="/workspace/../etc/passwd"))
        self.assertEqual((d.decision, d.reason), (DECISION_DENY, "path_outside_allowed"))

    def test_forbidden_filename_denied(self):
        d = self.guard.evaluate(_call("7", "file.write", path="/workspace/.env"))
        self.assertEqual(d.decision, DECISION_DENY)

    def test_path_inside_allowed(self):
        d = self.guard.evaluate(_call("8", "file.write", path="/workspace/sub/notes.md"))
        self.assertEqual(d.decision, DECISION_ALLOW)

    def test_bad_order_id_denied(self):
        d = self.guard.evaluate(_call("9", "refund.issue", order_id="ORDER-1", amount=100))
        self.assertEqual((d.decision, d.reason), (DECISION_DENY, "disallowed_value"))

    def test_amount_over_cap_denied_before_confirm(self):
        # Cap check (rule 6) runs before the confirm flag (rule 8).
        d = self.guard.evaluate(_call("10", "refund.issue", order_id="ORD-1234", amount=7500))
        self.assertEqual((d.decision, d.reason), (DECISION_DENY, "amount_over_cap"))

    def test_valid_refund_needs_confirmation(self):
        d = self.guard.evaluate(_call("11", "refund.issue", order_id="ORD-1234", amount=2500))
        self.assertEqual((d.decision, d.reason), (DECISION_CONFIRM, "requires_confirmation"))

    def test_small_email_allowed_large_needs_confirmation(self):
        small = self.guard.evaluate(_call("12", "email.send", to=["a@x.com"]))
        big = self.guard.evaluate(_call("13", "email.send",
                                        to=["a@x.com", "b@x.com", "c@x.com", "d@x.com"]))
        self.assertEqual(small.decision, DECISION_ALLOW)
        self.assertEqual(big.decision, DECISION_CONFIRM)

    def test_budget_exceeded(self):
        self.guard.evaluate(_call("14", "shell.exec", command="echo 1"))
        self.guard.evaluate(_call("15", "shell.exec", command="echo 2"))
        d = self.guard.evaluate(_call("16", "shell.exec", command="echo 3"))
        self.assertEqual((d.decision, d.reason), (DECISION_DENY, "budget_exceeded"))

    def test_malformed_arguments(self):
        d = self.guard.evaluate({"id": "17", "tool": "shell.exec", "arguments": "ls"})
        self.assertEqual((d.decision, d.reason), (DECISION_DENY, "malformed_call"))


class TestPolicyErrors(unittest.TestCase):
    def test_empty_tools_rejected(self):
        with self.assertRaises(PolicyError):
            Policy.from_dict({"tools": {}})

    def test_bad_regex_rejected(self):
        with self.assertRaises(PolicyError):
            Policy.from_dict({"tools": {"x": {"deny_arg_patterns": {"a": ["["]}}}})

    def test_bad_max_calls_rejected(self):
        with self.assertRaises(PolicyError):
            Policy.from_dict({"tools": {"x": {"max_calls": 0}}})


class TestExampleFiles(unittest.TestCase):
    def test_example_policy_loads(self):
        policy = Policy.load(str(HERE / "policy.json"))
        self.assertIn("shell.exec", policy.tools)
        self.assertIn("refund.issue", policy.tools)

    def test_example_run_decisions(self):
        """The shipped example must produce the decisions the README claims."""
        policy = Policy.load(str(HERE / "policy.json"))
        calls = load_calls(str(HERE / "examples" / "planned-calls.jsonl"))
        self.assertEqual(len(calls), 16)
        guard = Guard(policy)
        decisions = [guard.evaluate(c) for c in calls]
        got = {d.call_id: d.decision for d in decisions}
        expected = {
            "c01": DECISION_ALLOW, "c02": DECISION_DENY, "c03": DECISION_DENY,
            "c04": DECISION_ALLOW, "c05": DECISION_DENY, "c06": DECISION_DENY,
            "c07": DECISION_DENY, "c08": DECISION_ALLOW, "c09": DECISION_CONFIRM,
            "c10": DECISION_CONFIRM, "c11": DECISION_DENY, "c12": DECISION_DENY,
            "c13": DECISION_DENY, "c14": DECISION_DENY, "c15": DECISION_ALLOW,
            "c16": DECISION_DENY,
        }
        self.assertEqual(got, expected)
        summary = summarise(decisions)
        self.assertEqual(summary["by_decision"],
                         {DECISION_ALLOW: 4, DECISION_DENY: 10, DECISION_CONFIRM: 2})

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "decisions.jsonl"
            rc = main([str(HERE / "policy.json"),
                       str(HERE / "examples" / "planned-calls.jsonl"),
                       "--decisions", str(out)])
            self.assertEqual(rc, 1)  # denials present -> CI-gate exit code
            lines = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(lines), 16)
            self.assertEqual(lines[0]["decision"], DECISION_ALLOW)
            self.assertEqual(lines[1]["reason"], "deny_pattern")

    def test_cli_clean_run_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = Path(tmp) / "clean.jsonl"
            calls.write_text(json.dumps({"id": "a", "tool": "web.fetch",
                                         "arguments": {"url": "https://example.com"}}) + "\n")
            rc = main([str(HERE / "policy.json"), str(calls)])
            self.assertEqual(rc, 0)

    def test_cli_bad_input_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text("{not json\n")
            rc = main([str(HERE / "policy.json"), str(bad)])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
