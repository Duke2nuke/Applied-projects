# Day 36 — commit-guard: Conventional Commits Message Linter (Day C: community / open-source)

A stdlib-only CLI that lints commit messages against
[Conventional Commits](https://www.conventionalcommits.org/) plus the
house rules most open-source projects actually enforce in review — so a
bad message gets caught on your machine, not in a maintainer's reply.

## The problem

Open-source projects (GSoC orgs, Winter of Code, any repo with a
changelog) expect messages like `fix(auth): reject expired tokens`.
What they get from new contributors is `Fixed stuff.`, `update`,
`WIP`, or a 120-character subject with the explanation crammed into it.
The maintainer then either asks for a rebase or silently fixes it
themselves — both cost goodwill. Existing linters (commitlint) need
Node and a config file; this is one Python file, zero dependencies,
runnable as a `commit-msg` hook or a CI gate.

## What it does

    python commit_guard.py <message-file>
    python commit_guard.py --message "fix(auth): reject expired tokens"
    echo "fix: ..." | python commit_guard.py --stdin
    python commit_guard.py --range 5 --repo /path/to/repo
    python commit_guard.py --message "Fix: Fixed it." --fix

Rules (E = error, fails the check; W = warning, fails only with `--strict`):

| Code | Rule |
|------|------|
| E01 | Message / subject is empty |
| E02 | Subject is not `type[(scope)][!]: description` |
| E03 | Unknown type, or type not lowercase (`feat, fix, docs, style, refactor, perf, test, build, ci, chore, revert`) |
| E04 | Description after the colon is empty |
| E05 | Subject over 72 chars |
| E06 | No blank line between subject and body |
| W01 | Subject over 50 chars (still readable in `git log --oneline`) |
| W02 | Description starts with a capital letter |
| W03 | Description ends with a period |
| W04 | Description in past tense (`fixed` → `fix`) |
| W05 | Vague description (`stuff`, `misc`, `fix bug`, `update`) |
| W06 | Body line over 72 chars |
| W07 | `!` without a `BREAKING CHANGE:` footer, or vice versa |
| W08 | Malformed footer line (`Fixes 142` instead of `Fixes #142`) |
| W09 | Subject contains WIP |

Other behaviour: merge commits are skipped by default
(`--include-merges` to lint them), `Revert "type: ..."` messages are
accepted, `--json` prints machine-readable results, `--fix` prints a
suggested corrected subject for the fixable problems (lowercase type,
trailing period, capitalised description, past-tense first word, body
glued to the subject — it also inserts the missing blank line),
`--fix --in-place <file>` rewrites the file with the suggestion
(exit 0 when it fixed something, 1 when no automatic fix exists),
`--allow-type` accepts an extra project-specific type (repeatable),
exit code is 0 pass / 1 fail / 2 usage error.

## Example run (real output, 1 Dec 2026)

Bad message (`examples/bad.txt`):

    $ python commit_guard.py examples/bad.txt
    FAIL: Fixed stuff.
      [E02] ERROR: Subject is not 'type[(scope)][!]: description'. (suggestion: e.g. 'fix(auth): reject expired tokens')
      [E06] ERROR: Missing blank line between subject and body. (suggestion: Put an empty line after the subject.)
      [W06] WARN : Body line 3 is 125 chars (max 72). (suggestion: Wrap the body at 72 columns.)

    0 passed, 1 failed, 0 skipped (1 checked)

Good message (`examples/good.txt`):

    $ python commit_guard.py examples/good.txt
    PASS: fix(auth): reject expired tokens on login

    1 passed, 0 failed, 0 skipped (1 checked)

`--fix` suggestion:

    $ python commit_guard.py --message "Fix: Fixed the login crash." --fix
    FAIL: Fix: Fixed the login crash.
      [E03] ERROR: Type 'Fix' must be lowercase. (suggestion: Use 'fix'.)
      [W03] WARN : Description ends with a period. (suggestion: Use 'Fixed the login crash'.)
      [W02] WARN : Description starts with a capital 'Fixed'. (suggestion: Use 'fixed'.)
      [W04] WARN : Description uses past tense 'Fixed' — commit messages describe what the commit does, in the imperative. (suggestion: Use 'fix' instead.)
      fixed: fix: fix the login crash

Use it as a hook (`.git/hooks/commit-msg`) — reject, or auto-fix:

    #!/bin/sh
    python /path/to/commit_guard.py "$1"

    # or, fix the trivial problems instead of rejecting:
    python /path/to/commit_guard.py --fix --in-place "$1"

Use it in CI:

    python commit_guard.py --range 10 --repo . --strict

Real-history check (1 Dec 2026): on a scratch repo with five
realistic commits (`feat: add search endpoint`,
`Fixed the login bug`, `wip`, `docs(readme): ...`, a merge commit),
`--range 5` passes 2, fails 2 (the WIP and the non-conventional
message), skips the merge — exit 1.

## Who would use this, and why

- **New open-source contributors** (GSoC / Winter of Code applicants):
  their first PRs stop getting "please fix the commit message" replies.
- **Maintainers of small repos**: a one-file CI gate with no Node
  toolchain, instead of adopting commitlint for a repo that has none.
- **Anyone learning Conventional Commits**: every finding carries a
  concrete suggestion, and `--fix` shows the corrected message, so the
  tool teaches the convention instead of just rejecting the input.

## Open source

MIT licensed (see `LICENSE`). Contributions welcome: new rules should
come with a test in `test_commit_guard.py` and an example in
`examples/`; the imperative-mood list in `PAST_TO_IMPERATIVE` is the
obvious place to extend. No network calls, no files are modified
unless you ask (the tool never rewrites git history).

## Results (run 1 Dec 2026)

- 46/46 unit + CLI tests pass
  (`python3 -m unittest test_commit_guard`), including a `--range` test
  against a real temporary git repo, `--in-place` rewrite tests, and
  `--allow-type` tests.
- Example files: `examples/good.txt` passes, `examples/bad.txt` fails
  with E02 + E06 + W06, `examples/good-breaking.txt`
  (`feat(api)!: drop v1 endpoints` + `BREAKING CHANGE:` footer) passes.
- `--range 5` on a five-commit scratch repo: 2 passed, 2 failed,
  1 merge skipped (see above).

## 2-minute explainer

**Problem:** open-source projects expect Conventional Commits messages,
but new contributors write `Fixed stuff.` and only find out in review.
**Approach:** a stdlib-only Python linter that parses the subject with
one regex, then checks the type, scope, breaking marker, description
style (lowercase, no trailing period, imperative mood, not vague),
body wrapping, blank-line separation, and footer shape
(`Fixes #123`, `BREAKING CHANGE:`) — each finding with a code, a
severity, and a concrete suggestion. It lints a file, a `-m` string,
stdin, or the last N commits of a repo, and `--fix` prints the
corrected subject. **Results:** 46/46 tests pass; the bundled bad
example fails with three findings and the good examples pass; a
five-commit scratch repo lints to 2 passed, 2 failed, 1 merge skipped.
**Limits:** the imperative-mood check is a small English word list, not
a grammar model — it will miss unusual verbs and can misread a proper
noun it doesn't know (a short allowlist covers the common ones); footer
detection only looks at the last paragraph; scopes are free-form by
design (only types are restricted, extendable with `--allow-type`);
`--range` splits commit messages on a control character a message
could theoretically contain; `--fix` refuses to guess when the type is
unknown or missing; it lints messages, it does not rewrite history or
enforce anything by itself — that needs the hook or CI step above.
