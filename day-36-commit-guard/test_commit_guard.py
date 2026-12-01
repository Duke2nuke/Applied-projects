"""Tests for commit-guard (run: python3 -m unittest test_commit_guard)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from commit_guard import (  # noqa: E402
    ALLOWED_TYPES,
    LintResult,
    lint_message,
    suggest_fix,
)


def codes(result):
    return [i.code for i in result.issues]


def errors(result):
    return [i.code for i in result.issues if i.severity == "error"]


class TestValidMessages(unittest.TestCase):
    def test_plain_feat_passes(self):
        r = lint_message("feat: add dark mode toggle")
        self.assertTrue(r.passed, codes(r))

    def test_scoped_fix_with_body_and_footer(self):
        r = lint_message(
            "fix(auth): reject expired tokens on login\n"
            "\n"
            "Tokens were accepted for up to an hour past expiry because\n"
            "the check compared against the wrong clock.\n"
            "\n"
            "Fixes #142\n")
        self.assertTrue(r.passed, codes(r))

    def test_breaking_change_with_bang_and_footer(self):
        r = lint_message(
            "feat(api)!: drop v1 endpoints\n"
            "\n"
            "BREAKING CHANGE: v1 endpoints are removed; use v2.\n")
        self.assertTrue(r.passed, codes(r))

    def test_revert_of_valid_message(self):
        r = lint_message('Revert "feat: add dark mode toggle"')
        self.assertTrue(r.passed, codes(r))

    def test_merge_commit_skipped(self):
        r = lint_message("Merge branch 'feature/x' into main")
        self.assertTrue(r.skipped)
        self.assertTrue(r.passed)

    def test_merge_commit_linted_when_requested(self):
        r = lint_message("Merge branch 'feature/x' into main",
                         skip_merges=False)
        self.assertFalse(r.skipped)
        self.assertIn("E02", errors(r))

    def test_proper_noun_starter_allowed(self):
        r = lint_message("docs: update README with API examples")
        self.assertNotIn("W02", codes(r))

    def test_all_types_accepted(self):
        for t in ALLOWED_TYPES:
            r = lint_message(f"{t}: do the thing")
            self.assertTrue(r.passed, (t, codes(r)))


class TestSubjectRules(unittest.TestCase):
    def test_empty_message(self):
        r = lint_message("")
        self.assertIn("E01", errors(r))

    def test_no_type_prefix(self):
        r = lint_message("add dark mode toggle")
        self.assertIn("E02", errors(r))

    def test_unknown_type(self):
        r = lint_message("feature: add dark mode")
        self.assertIn("E03", errors(r))

    def test_uppercase_type(self):
        r = lint_message("Fix: correct the typo")
        self.assertIn("E03", errors(r))

    def test_empty_description(self):
        r = lint_message("fix: ")
        self.assertIn("E04", errors(r))

    def test_empty_scope(self):
        r = lint_message("fix(): correct the typo")
        self.assertIn("E02", errors(r))

    def test_subject_too_long(self):
        r = lint_message("fix: " + "x" * 70)
        self.assertIn("E05", errors(r))

    def test_subject_over_50_warns(self):
        r = lint_message("fix: " + "x" * 48)
        self.assertIn("W01", codes(r))
        self.assertTrue(r.passed)

    def test_trailing_period_warns(self):
        r = lint_message("fix: correct the typo.")
        self.assertIn("W03", codes(r))

    def test_capitalised_description_warns(self):
        r = lint_message("fix: Correct the typo")
        self.assertIn("W02", codes(r))

    def test_past_tense_warns(self):
        r = lint_message("fix: fixed the login crash")
        self.assertIn("W04", codes(r))

    def test_vague_description_warns(self):
        for vague in ("fix: stuff", "chore: misc", "fix: fix bug"):
            r = lint_message(vague)
            self.assertIn("W05", codes(r), vague)

    def test_wip_warns(self):
        r = lint_message("feat: WIP new dashboard")
        self.assertIn("W09", codes(r))


class TestBodyAndFooterRules(unittest.TestCase):
    def test_missing_blank_line(self):
        r = lint_message("fix: correct the typo\nBody starts at once.")
        self.assertIn("E06", errors(r))

    def test_long_body_line_warns(self):
        r = lint_message("fix: correct the typo\n\n" + "x" * 80)
        self.assertIn("W06", codes(r))

    def test_breaking_footer_without_bang(self):
        r = lint_message("feat(api): drop v1 endpoints\n\n"
                         "BREAKING CHANGE: v1 is gone.\n")
        self.assertIn("W07", codes(r))

    def test_bang_without_breaking_footer(self):
        r = lint_message("feat(api)!: drop v1 endpoints\n")
        self.assertIn("W07", codes(r))

    def test_malformed_footer_line(self):
        r = lint_message("fix: correct the typo\n\nFixes 142\n")
        self.assertIn("W08", codes(r))

    def test_wellformed_footer_passes(self):
        r = lint_message("fix: correct the typo\n\nFixes #142\n")
        self.assertTrue(r.passed, codes(r))


class TestSuggestFix(unittest.TestCase):
    def test_fix_lowercases_type_and_strips_period(self):
        self.assertEqual(
            suggest_fix("Fix: Correct the typo."),
            "fix: correct the typo")

    def test_fix_past_tense_to_imperative(self):
        self.assertEqual(
            suggest_fix("fix: fixed the login crash"),
            "fix: fix the login crash")

    def test_fix_keeps_scope_and_bang(self):
        self.assertEqual(
            suggest_fix("Feat(api)!: Added v2 endpoints."),
            "feat(api)!: add v2 endpoints")

    def test_fix_unfixable_returns_none(self):
        self.assertIsNone(suggest_fix("just some words"))
        self.assertIsNone(suggest_fix(""))
        self.assertIsNone(suggest_fix("feature: add dark mode"))

    def test_fix_keeps_body(self):
        fixed = suggest_fix("fix: Fixed it.\n\nSome body text.")
        self.assertEqual(fixed, "fix: fix it\n\nSome body text.")

    def test_fix_inserts_blank_line(self):
        fixed = suggest_fix("fix: Fixed it.\nBody glued on.")
        self.assertEqual(fixed, "fix: fix it\n\nBody glued on.")

    def test_allow_type(self):
        r = lint_message("release: cut v1.2.0")
        self.assertIn("E03", errors(r))
        r = lint_message("release: cut v1.2.0",
                         allowed_types=("feat", "fix", "release"))
        self.assertTrue(r.passed, codes(r))


class TestCliAndRange(unittest.TestCase):
    def run_cli(self, *argv, **kwargs):
        proc = subprocess.run(
            [sys.executable, "commit_guard.py", *argv],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, **kwargs)
        return proc

    def test_cli_pass_exit_0(self):
        p = self.run_cli("--message", "feat: add dark mode toggle")
        self.assertEqual(p.returncode, 0)
        self.assertIn("PASS", p.stdout)

    def test_cli_fail_exit_1(self):
        p = self.run_cli("--message", "add dark mode toggle")
        self.assertEqual(p.returncode, 1)
        self.assertIn("FAIL", p.stdout)
        self.assertIn("E02", p.stdout)

    def test_cli_json_output(self):
        p = self.run_cli("--message", "add dark mode", "--json")
        self.assertEqual(p.returncode, 1)
        data = json.loads(p.stdout)
        self.assertFalse(data[0]["passed"])
        self.assertIn("E02", [i["code"] for i in data[0]["issues"]])
        p = self.run_cli("--message", "fix: stuff", "--json")
        self.assertEqual(p.returncode, 0)
        data = json.loads(p.stdout)
        self.assertTrue(data[0]["passed"])
        self.assertIn("W05", [i["code"] for i in data[0]["issues"]])

    def test_cli_strict_turns_warning_into_failure(self):
        p = self.run_cli("--message", "fix: correct the typo.",
                         "--strict")
        self.assertEqual(p.returncode, 1)

    def test_cli_missing_file_exit_2(self):
        p = self.run_cli("no-such-file.txt")
        self.assertEqual(p.returncode, 2)

    def test_cli_stdin(self):
        p = self.run_cli("--stdin", input="feat: add search\n")
        self.assertEqual(p.returncode, 0)

    def test_range_mode_on_temp_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True)
            subprocess.run(["git", "-C", tmp, "config", "user.email",
                            "test@example.com"], check=True)
            subprocess.run(["git", "-C", tmp, "config", "user.name",
                            "Test"], check=True)
            open(os.path.join(tmp, "a.txt"), "w").write("a")
            subprocess.run(["git", "-C", tmp, "add", "."], check=True)
            subprocess.run(["git", "-C", tmp, "commit", "-q", "-m",
                            "feat: add first file"], check=True)
            open(os.path.join(tmp, "b.txt"), "w").write("b")
            subprocess.run(["git", "-C", tmp, "add", "."], check=True)
            subprocess.run(["git", "-C", tmp, "commit", "-q", "-m",
                            "random words here"], check=True)
            p = self.run_cli("--range", "2", "--repo", tmp)
            self.assertEqual(p.returncode, 1)
            self.assertIn("1 passed, 1 failed", p.stdout)

    def test_types_flag(self):
        p = self.run_cli("--types")
        self.assertEqual(p.returncode, 0)
        self.assertIn("feat", p.stdout)

    def test_allow_type_flag(self):
        p = self.run_cli("--message", "release: cut v1.2.0")
        self.assertEqual(p.returncode, 1)
        p = self.run_cli("--message", "release: cut v1.2.0",
                         "--allow-type", "release")
        self.assertEqual(p.returncode, 0)

    def test_in_place_rewrites_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "msg.txt")
            open(path, "w").write("Fix: Fixed the login crash.\n")
            p = self.run_cli(path, "--fix", "--in-place")
            self.assertEqual(p.returncode, 0)
            self.assertIn("rewrote", p.stdout)
            self.assertEqual(open(path).read(),
                             "fix: fix the login crash\n")
            # Re-linting the rewritten file now passes.
            p = self.run_cli(path)
            self.assertEqual(p.returncode, 0)

    def test_in_place_unfixable_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "msg.txt")
            open(path, "w").write("just some words\n")
            p = self.run_cli(path, "--fix", "--in-place")
            self.assertEqual(p.returncode, 1)
            self.assertEqual(open(path).read(), "just some words\n")

    def test_in_place_needs_fix_and_file(self):
        p = self.run_cli("--message", "fix: x", "--in-place")
        self.assertEqual(p.returncode, 2)


if __name__ == "__main__":
    unittest.main()
