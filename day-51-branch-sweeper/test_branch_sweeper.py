#!/usr/bin/env python3
"""Tests for branch_sweeper. Pure-logic tests plus a real-git integration
test that builds a throwaway repo with backdated commits."""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from branch_sweeper import Branch, classify, classify_all, collect_branches, main

NOW = 1_800_000_000  # fixed clock for pure tests
DAY = 86400


def branch(name, age_days, merged=False, current=False, gone=False):
    return Branch(
        name=name,
        last_commit_unix=NOW - age_days * DAY,
        author="Test",
        upstream_gone=gone,
        merged_into_base=merged,
        is_current=current,
    )


class TestClassify(unittest.TestCase):
    def test_merged_branch_is_safe(self):
        v = classify(branch("feature/login", 10, merged=True), "main", 30, NOW)
        self.assertEqual(v.bucket, "safe_to_delete")
        self.assertEqual(v.suggested_command, "git branch -d feature/login")

    def test_merged_recent_branch_still_safe(self):
        v = classify(branch("fix/typo", 0, merged=True), "main", 30, NOW)
        self.assertEqual(v.bucket, "safe_to_delete")

    def test_current_branch_protected_even_if_merged(self):
        v = classify(branch("feature/wip", 5, merged=True, current=True), "main", 30, NOW)
        self.assertEqual(v.bucket, "protected")

    def test_base_protected(self):
        v = classify(branch("main", 0, merged=True), "main", 30, NOW)
        self.assertEqual(v.bucket, "protected")

    def test_develop_and_release_protected(self):
        for name in ("develop", "master", "release/1.2", "hotfix/cve"):
            v = classify(branch(name, 90, merged=True), "main", 30, NOW)
            self.assertEqual(v.bucket, "protected", name)

    def test_stale_unmerged_needs_review_never_safe(self):
        v = classify(branch("experiment/old", 120), "main", 30, NOW)
        self.assertEqual(v.bucket, "stale_review")
        self.assertEqual(v.suggested_command, "")

    def test_exactly_at_threshold_is_active(self):
        v = classify(branch("feature/x", 30), "main", 30, NOW)
        self.assertEqual(v.bucket, "active")

    def test_one_day_past_threshold_is_stale(self):
        v = classify(branch("feature/x", 31), "main", 30, NOW)
        self.assertEqual(v.bucket, "stale_review")

    def test_recent_unmerged_is_active(self):
        v = classify(branch("feature/search", 2), "main", 30, NOW)
        self.assertEqual(v.bucket, "active")

    def test_gone_upstream_reason_recorded(self):
        v = classify(branch("feature/done", 10, merged=True, gone=True), "main", 30, NOW)
        self.assertTrue(any("gone" in r for r in v.reasons))

    def test_future_commit_age_clamped_to_zero(self):
        v = classify(branch("feature/x", -3), "main", 30, NOW)
        self.assertEqual(v.age_days, 0)
        self.assertEqual(v.bucket, "active")

    def test_custom_base(self):
        v = classify(branch("develop", 5, merged=True), "develop", 30, NOW)
        self.assertEqual(v.bucket, "protected")

    def test_sort_order_safe_first_protected_last(self):
        verdicts = classify_all(
            [
                branch("main", 0, merged=True, current=True),
                branch("feature/active", 1),
                branch("experiment/old", 90),
                branch("feature/done", 40, merged=True),
            ],
            "main",
            30,
            NOW,
        )
        self.assertEqual(
            [v.bucket for v in verdicts],
            ["safe_to_delete", "stale_review", "active", "protected"],
        )


def git(repo, *args, days_ago=0):
    env = dict(os.environ)
    when = str(int(time.time()) - days_ago * DAY)
    env.update(
        GIT_AUTHOR_DATE=f"@{when} +0000",
        GIT_COMMITTER_DATE=f"@{when} +0000",
        GIT_AUTHOR_NAME="Demo",
        GIT_AUTHOR_EMAIL="demo@example.com",
        GIT_COMMITTER_NAME="Demo",
        GIT_COMMITTER_EMAIL="demo@example.com",
    )
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, env=env
    )


def make_demo_repo(root: Path) -> Path:
    repo = root / "demo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    (repo / "app.txt").write_text("v1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial", days_ago=130)
    # merged feature
    git(repo, "checkout", "-b", "feature/login")
    (repo / "login.txt").write_text("login\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "login", days_ago=40)
    git(repo, "checkout", "main")
    git(repo, "merge", "--no-ff", "feature/login", "-m", "merge login", days_ago=39)
    # stale unmerged experiment
    git(repo, "checkout", "-b", "experiment/old-parser")
    (repo / "parser.txt").write_text("wip\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "parser wip", days_ago=120)
    git(repo, "checkout", "main")
    # active feature
    git(repo, "checkout", "-b", "feature/search")
    (repo / "search.txt").write_text("search\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "search", days_ago=2)
    git(repo, "checkout", "main")
    return repo


class TestRealRepo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = make_demo_repo(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def buckets(self):
        branches, base = collect_branches(str(self.repo), None)
        verdicts = classify_all(branches, base, 30, int(time.time()))
        return base, {v.name: v.bucket for v in verdicts}

    def test_base_detected_as_main(self):
        base, _ = self.buckets()
        self.assertEqual(base, "main")

    def test_real_buckets(self):
        _, b = self.buckets()
        self.assertEqual(b["feature/login"], "safe_to_delete")
        self.assertEqual(b["experiment/old-parser"], "stale_review")
        self.assertEqual(b["feature/search"], "active")
        self.assertEqual(b["main"], "protected")

    def test_check_exit_code(self):
        self.assertEqual(main([str(self.repo), "--check"]), 1)

    def test_delete_requires_yes(self):
        self.assertEqual(main([str(self.repo), "--delete-merged"]), 2)
        _, b = self.buckets()
        self.assertIn("feature/login", b)  # nothing deleted

    def test_delete_merged_only_deletes_safe(self):
        self.assertEqual(main([str(self.repo), "--delete-merged", "--yes"]), 0)
        _, b = self.buckets()
        self.assertNotIn("feature/login", b)
        self.assertIn("experiment/old-parser", b)  # stale unmerged kept
        self.assertIn("feature/search", b)
        self.assertIn("main", b)

    def test_not_a_repo_errors_cleanly(self):
        self.assertEqual(main([self.tmp.name]), 2)

    def test_unknown_base_errors_cleanly(self):
        self.assertEqual(main([str(self.repo), "--base", "nope"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
