# Day 51 — branch-sweeper: Find the Git Branches Safe to Delete (Day C: community / open-source)

A stdlib-only CLI that audits your local git branches and sorts them into
**safe to delete** (fully merged — no commits lost), **stale, review first**
(unmerged and untouched for a while), **active**, and **protected**.
Read-only by default; the only write path needs two explicit flags and
still uses git's own safe delete.

## Who would use this, and why

- **Anyone whose `git branch` output scrolls** — merged feature branches
  from finished PRs pile up because deleting them one by one means
  checking each one. This does the checking: merged into `main` means
  deleting loses nothing, and it prints the exact `git branch -d`
  command per branch.
- **People burned by `git branch -D`** — the force-delete flag is how
  unmerged work disappears. branch-sweeper never suggests `-D`, never
  deletes an unmerged branch, and its `--delete-merged --yes` path uses
  `git branch -d`, which git itself refuses if a branch is not merged.
  Two independent safety checks, not one.
- **Teams doing a repo cleanup / onboarding** — the stale list (with age
  and last author) is the agenda for "is anyone still using this?", and
  `--json` feeds it into scripts. `--check` exits 1 when deletable
  branches exist, so it works as a pre-commit or CI nag.
- **Students and open-source contributors** — one dependency-free file
  (~290 lines) you can read end to end, with the classification logic
  separated from the git calls so it is testable without a repo.

## Install / run

No dependencies — Python 3.10+ standard library, plus `git` on PATH.

```bash
python branch_sweeper.py                 # audit the repo in the current directory
python branch_sweeper.py ~/code/myrepo   # audit another repo
python branch_sweeper.py --days 90       # stale = untouched for 90+ days (default 30)
python branch_sweeper.py --base develop  # judge merged-ness against develop
python branch_sweeper.py --json          # machine-readable output
python branch_sweeper.py --check         # exit 1 if anything is safe to delete
python branch_sweeper.py --delete-merged --yes   # actually delete the safe list
```

Try it on a synthetic demo repo (backdated commits, nothing real touched):

```bash
python examples/make_demo_repo.py /tmp/bs-demo
```

## What it checks

- **SAFE TO DELETE** — branch tip is fully merged into the base branch
  (`main`/`master`/`trunk` auto-detected, or `--base`). Suggested
  command printed; deletion only via `--delete-merged --yes`.
- **STALE, REVIEW FIRST** — not merged and last commit older than
  `--days`. Reported with age and last author. This tool will never
  delete these; a human decides.
- **ACTIVE** — not merged, recently touched. Left alone.
- **PROTECTED** — `main`, `master`, `develop`, `dev`, `trunk`,
  `release/*`, `hotfix/*`, the base branch, and whatever you currently
  have checked out — even if merged.
- **Gone upstream** — if a branch tracked a remote branch that no longer
  exists (the classic "PR merged, remote cleaned up" signal), that is
  noted in its reasons.

## Example input / output

Synthetic demo repo from `examples/make_demo_repo.py` (full capture in
`examples/report.txt`, JSON in `examples/results.json`):

```
$ python branch_sweeper.py /tmp/bs-demo/demo-repo
branch-sweeper: 4 local branch(es), base=main, stale threshold=30 days
  1 safe to delete, 1 stale to review, 1 active, 1 protected

SAFE TO DELETE (merged, no commits lost)
  feature/login  (40d old, last author: Demo)
      - fully merged into main; deleting loses no commits
      $ git branch -d feature/login

STALE, REVIEW FIRST (not merged)
  experiment/old-parser  (120d old, last author: Demo)
      - not merged into main and untouched for 120 days (threshold 30); check before deleting

ACTIVE (leave alone)
  feature/search  (2d old, last author: Demo)
      - not merged, last touched 2 day(s) ago

PROTECTED (never suggested)
  main  (39d old, last author: Demo)
      - currently checked out
```

## 2-minute interview explainer

**Problem.** Local branches accumulate silently. `git branch` shows a
merged branch and a branch holding three weeks of unmerged work in
exactly the same way, so people either never clean up or force-delete
and lose work.

**Approach.** Two layers. A pure classification function takes branch
facts (age, merged-into-base, current, upstream-gone) and returns a
bucket with human-readable reasons — no git calls, so every rule is
unit-testable with a fixed clock. A thin git layer collects the facts
with `git for-each-ref` (one call for name, commit date, author,
upstream and its `[gone]` marker) and `git branch --merged <base>` for
merged-ness. Precedence matters: protected beats merged, so your
current branch and `release/*` are never suggested even when merged;
stale-unmerged is reported but has no suggested delete command at all.

**Results.** On the synthetic demo repo: 4 branches correctly split
1/1/1/1 (safe/stale/active/protected), `--check` exits 1, and
`--delete-merged --yes` deletes exactly the merged branch while keeping
the stale unmerged one. 20/20 tests passing — 13 pure-logic tests
(boundary at exactly `--days`, future-dated commits clamped to age 0,
protected names, sort order) and 7 integration tests against a real
throwaway git repo with backdated commits, including "delete without
`--yes` deletes nothing".

**Limits.** Local branches only — it never touches remotes, and a
branch merged via squash-merge or rebase on GitHub is *not* an ancestor
of `main`, so it lands in stale/active rather than safe; that is the
safe direction to err, but it means squash-merge workflows get review
items instead of one-click cleanup. Age is last-commit time, not last
checkout time (git does not record that reliably). It does not check
for uncommitted work in other worktrees.

## Tests

```bash
python -m unittest test_branch_sweeper -v   # 20 tests
```

## Contributing

Issues and PRs welcome. Good first contributions: squash-merge detection
via `git cherry`, worktree awareness, or a `--remote` report mode
(report-only — deleting remote branches should stay a deliberate human
act). Please add a test for any new classification rule; the pure
`classify()` function is where rules belong.

## Licence

MIT — see `LICENSE`. Use it, fork it, ship it.
