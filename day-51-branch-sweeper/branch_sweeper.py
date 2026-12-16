#!/usr/bin/env python3
"""branch-sweeper: audit local git branches and find the ones safe to delete.

Every long-lived repo accumulates local branches: merged feature branches
nobody cleaned up, experiments from months ago, branches whose remote was
deleted after the PR merged. `git branch` lists them all identically, so
people either delete nothing (clutter forever) or reach for
`git branch -D` (and occasionally lose work).

branch-sweeper sorts every local branch into one of four buckets:

- PROTECTED       main/master/develop/release/*, the base branch, and the
                  branch you are currently on. Never suggested for deletion.
- SAFE TO DELETE  fully merged into the base branch. `git branch -d`
                  will accept these; no commit is lost.
- STALE, REVIEW   not merged and untouched for longer than --days.
                  Possibly abandoned, possibly precious. Reported with
                  age and last author so a human decides. Never deleted
                  by this tool.
- ACTIVE          not merged, recently touched. Left alone.

It is read-only by default. The only write path is
`--delete-merged --yes`, which deletes exactly the SAFE TO DELETE list
using `git branch -d` (the safe form: git itself refuses if a branch
turns out not to be merged).

Stdlib only. Requires git on PATH and Python 3.10+.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROTECTED_NAMES = {"main", "master", "develop", "dev", "trunk"}
PROTECTED_PREFIXES = ("release/", "hotfix/")


@dataclass
class Branch:
    name: str
    last_commit_unix: int
    author: str = ""
    upstream: str = ""
    upstream_gone: bool = False
    merged_into_base: bool = False
    is_current: bool = False


@dataclass
class Verdict:
    name: str
    bucket: str  # protected | safe_to_delete | stale_review | active
    age_days: int
    author: str
    reasons: list[str] = field(default_factory=list)
    suggested_command: str = ""


def is_protected(name: str, base: str, is_current: bool) -> bool:
    return (
        is_current
        or name == base
        or name in PROTECTED_NAMES
        or name.startswith(PROTECTED_PREFIXES)
    )


def classify(branch: Branch, base: str, stale_days: int, now_unix: int) -> Verdict:
    age_days = max(0, (now_unix - branch.last_commit_unix) // 86400)
    reasons: list[str] = []
    if branch.upstream_gone:
        reasons.append("upstream remote branch is gone (PR likely merged and cleaned up)")

    if is_protected(branch.name, base, branch.is_current):
        if branch.is_current:
            reasons.append("currently checked out")
        elif branch.name == base:
            reasons.append(f"base branch ({base})")
        else:
            reasons.append("protected branch name")
        return Verdict(branch.name, "protected", age_days, branch.author, reasons)

    if branch.merged_into_base:
        reasons.append(f"fully merged into {base}; deleting loses no commits")
        return Verdict(
            branch.name,
            "safe_to_delete",
            age_days,
            branch.author,
            reasons,
            suggested_command=f"git branch -d {branch.name}",
        )

    if age_days > stale_days:
        reasons.append(
            f"not merged into {base} and untouched for {age_days} days "
            f"(threshold {stale_days}); check before deleting"
        )
        return Verdict(branch.name, "stale_review", age_days, branch.author, reasons)

    reasons.append(f"not merged, last touched {age_days} day(s) ago")
    return Verdict(branch.name, "active", age_days, branch.author, reasons)


def classify_all(
    branches: list[Branch], base: str, stale_days: int, now_unix: int
) -> list[Verdict]:
    verdicts = [classify(b, base, stale_days, now_unix) for b in branches]
    order = {"safe_to_delete": 0, "stale_review": 1, "active": 2, "protected": 3}
    return sorted(verdicts, key=lambda v: (order[v.bucket], -v.age_days, v.name))


# ---------------------------------------------------------------- git layer

class GitError(RuntimeError):
    pass


def _git(repo: str, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", repo, *args], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout


def collect_branches(repo: str, base: str | None) -> tuple[list[Branch], str]:
    """Read local branches from a real repo. Returns (branches, base_used)."""
    try:
        _git(repo, "rev-parse", "--git-dir")
    except GitError as exc:
        raise GitError(f"{repo!r} is not a git repository ({exc})") from exc

    current = _git(repo, "branch", "--show-current").strip()
    fmt = "%(refname:short)%00%(committerdate:unix)%00%(authorname)%00%(upstream:short)%00%(upstream:track)"
    raw = _git(repo, "for-each-ref", f"--format={fmt}", "refs/heads/")
    branches: list[Branch] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        name, ts, author, upstream, track = (line.split("\x00") + [""] * 5)[:5]
        branches.append(
            Branch(
                name=name,
                last_commit_unix=int(ts),
                author=author,
                upstream=upstream,
                upstream_gone="[gone]" in track,
                is_current=(name == current),
            )
        )
    if not branches:
        raise GitError("no local branches found (empty repository?)")

    names = {b.name for b in branches}
    if base is None:
        base = next((c for c in ("main", "master", "trunk") if c in names), current)
    if base not in names:
        raise GitError(f"base branch {base!r} does not exist locally")

    merged = {
        line.strip()
        for line in _git(
            repo, "branch", "--merged", base, "--format=%(refname:short)"
        ).splitlines()
        if line.strip()
    }
    for b in branches:
        b.merged_into_base = b.name in merged
    return branches, base


def delete_merged(repo: str, verdicts: list[Verdict]) -> list[str]:
    """Delete only safe_to_delete branches, with git's own safety check."""
    deleted = []
    for v in verdicts:
        if v.bucket != "safe_to_delete":
            continue
        _git(repo, "branch", "-d", v.name)  # -d refuses unmerged branches
        deleted.append(v.name)
    return deleted


# ---------------------------------------------------------------- reporting

BUCKET_TITLES = {
    "safe_to_delete": "SAFE TO DELETE (merged, no commits lost)",
    "stale_review": "STALE, REVIEW FIRST (not merged)",
    "active": "ACTIVE (leave alone)",
    "protected": "PROTECTED (never suggested)",
}


def render_report(verdicts: list[Verdict], base: str, stale_days: int) -> str:
    counts = {k: sum(1 for v in verdicts if v.bucket == k) for k in BUCKET_TITLES}
    lines = [
        f"branch-sweeper: {len(verdicts)} local branch(es), base={base}, "
        f"stale threshold={stale_days} days",
        f"  {counts['safe_to_delete']} safe to delete, "
        f"{counts['stale_review']} stale to review, "
        f"{counts['active']} active, {counts['protected']} protected",
    ]
    for bucket, title in BUCKET_TITLES.items():
        group = [v for v in verdicts if v.bucket == bucket]
        if not group:
            continue
        lines.append("")
        lines.append(title)
        for v in group:
            lines.append(f"  {v.name}  ({v.age_days}d old, last author: {v.author or '?'})")
            for reason in v.reasons:
                lines.append(f"      - {reason}")
            if v.suggested_command:
                lines.append(f"      $ {v.suggested_command}")
    if counts["safe_to_delete"]:
        lines.append("")
        lines.append(
            "Re-run with --delete-merged --yes to delete the safe list, "
            "or run the commands above yourself."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="branch-sweeper",
        description="Audit local git branches: merged (safe to delete), "
        "stale (review), active, protected. Read-only by default.",
    )
    parser.add_argument("repo", nargs="?", default=".", help="path to git repo (default: .)")
    parser.add_argument("--base", default=None, help="branch merged-ness is judged against (default: main/master/trunk, else current)")
    parser.add_argument("--days", type=int, default=30, help="stale threshold in days (default: 30)")
    parser.add_argument("--json", action="store_true", help="machine-readable JSON output")
    parser.add_argument("--check", action="store_true", help="exit 1 if any branch is safe to delete (CI/pre-commit nag)")
    parser.add_argument("--delete-merged", action="store_true", help="delete the safe-to-delete list (requires --yes)")
    parser.add_argument("--yes", action="store_true", help="confirm --delete-merged")
    args = parser.parse_args(argv)

    if args.days < 0:
        parser.error("--days must be >= 0")
    if args.delete_merged and not args.yes:
        print("refusing to delete without --yes (dry run first, then add --yes)", file=sys.stderr)
        return 2

    try:
        branches, base = collect_branches(args.repo, args.base)
    except GitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    verdicts = classify_all(branches, base, args.days, int(time.time()))

    if args.delete_merged:
        try:
            deleted = delete_merged(args.repo, verdicts)
        except GitError as exc:
            print(f"error while deleting: {exc}", file=sys.stderr)
            return 2
        print(f"deleted {len(deleted)} merged branch(es): {', '.join(deleted) or '(none)'}")
        return 0

    if args.json:
        payload = {
            "repo": str(Path(args.repo)),
            "base": base,
            "stale_days": args.days,
            "branches": [asdict(v) for v in verdicts],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(render_report(verdicts, base, args.days))

    if args.check and any(v.bucket == "safe_to_delete" for v in verdicts):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
