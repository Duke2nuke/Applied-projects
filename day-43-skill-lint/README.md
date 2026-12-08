# Day 43 — skill-lint: Validate Agent Skills Against the Spec (Day A: trending-skill)

A stdlib-only CLI that checks an Agent Skill directory against the
[Agent Skills specification](https://agentskills.io/specification) and
tells you exactly what is wrong, with file:line locations — before you
ship the skill to an agent that will silently ignore the broken parts.

## The trend

Agent Skills are the breakout format of this week in agent-native
tooling. The 7 Dec 2026 AI Open Source Trends report
([HuggerHustle/ai-radar #413](https://github.com/HuggerHustle/ai-radar/issues/413))
flags "agent-native infrastructure" as the dominant trend, with
`google-labs-code/stitch-skills` (+2,852 stars in a day, 16 Agent Skills
for the Stitch MCP server) and `RinDig/icm-architect` (+2,723 stars,
folder structure as agent architecture) as the two biggest spikes.
Every one of those skills is a directory with a `SKILL.md` file — and
the spec is strict about its frontmatter. A bad `name` or a description
over 1,024 characters does not raise an error at load time; the skill
just fails validation or never triggers. This linter catches that
before deployment, the same way `skills-ref validate` does, without
needing Node or any dependency.

## What it does

`skill_lint.py` — parser, validator, and two output formats:

- **Frontmatter rules, straight from the spec** — `name` is required,
  1–64 characters, lowercase letters/digits/hyphens only, no leading,
  trailing or consecutive hyphens, and must match the parent directory
  name; `description` is required, non-empty, at most 1,024 characters;
  `compatibility` at most 500 characters; `metadata` must be a
  string-to-string map; `allowed-tools` a space-separated string.
- **Structure checks** — missing `SKILL.md`, missing or unterminated
  frontmatter, duplicate fields, unknown fields (warning: agents ignore
  them), empty body.
- **Body checks** — a body over 500 lines is a warning (the spec says
  move detail into `references/`); every relative Markdown link in the
  body is checked against the skill directory, so a `[guide](references/guide.md)`
  pointing at a file that does not exist is an error, and an absolute
  path (`/etc/guide.md`) is an error too. `https://` links are left alone.
- **Quality warnings** — a description under 40 characters, or one that
  never says *when* to use the skill ("Use when ..."), is flagged,
  because the spec asks descriptions to carry both what and when.
- **Whole directories** — point it at a folder of skills and it validates
  every child directory that contains a `SKILL.md`.
- **Script-friendly** — exit 0 valid, 1 validation errors, 2 usage
  error; `--json` prints the full structured report; `--strict` makes
  warnings fail too, for CI.

## How to run

```bash
# No dependencies — Python 3.9+ standard library only.
python skill_lint.py examples/csv-summariser
python skill_lint.py examples/broken-skill
python skill_lint.py examples            # validate all three example skills
python skill_lint.py examples/broken-skill --json
python skill_lint.py examples/edge-skill --strict   # warnings fail in CI
```

## Example output

The valid example passes clean:

```text
$ python skill_lint.py examples/csv-summariser
csv-summariser: OK

1 skill(s), 0 error(s), 0 warning(s) — VALID
```

The broken example fails with 5 errors and 2 warnings:

```text
$ python skill_lint.py examples/broken-skill
broken-skill:
  broken-skill/SKILL.md:4: WARNING [UNKNOWN_FIELD] Frontmatter field 'flavour' is not in the spec; it will be ignored by agents.
  broken-skill/SKILL.md:2: ERROR [BAD_NAME] 'name' 'Broken_Skill' must be lowercase letters, digits and hyphens only, with no leading, trailing or consecutive hyphens.
  broken-skill/SKILL.md:2: ERROR [NAME_DIRECTORY_MISMATCH] 'name' 'Broken_Skill' must match the parent directory name 'broken-skill'.
  broken-skill/SKILL.md:3: WARNING [DESCRIPTION_TOO_SHORT] 'description' is very short; the spec asks it to say what the skill does and when to use it.
  broken-skill/SKILL.md:5: ERROR [COMPATIBILITY_TOO_LONG] 'compatibility' is 671 characters; the spec allows at most 500.
  broken-skill/SKILL.md: ERROR [MISSING_REFERENCE] Body references 'references/guide.md' but that file does not exist in the skill directory.
  broken-skill/SKILL.md: ERROR [ABSOLUTE_REFERENCE] Body links to absolute path '/etc/guide.md'; references must be relative to the skill root.

1 skill(s), 5 error(s), 2 warning(s) — INVALID
```

The edge example is valid but warns: its body is 516 lines, over the
spec's 500-line recommendation.

## Tests

```bash
python -m unittest test_skill_lint -v
```

25/25 tests pass, covering every rule above plus the CLI: valid skill,
each name/description/frontmatter/body/reference failure, JSON output,
whole-directory validation, `--strict`, and exit codes 0/1/2.

## Limits

- The frontmatter parser is deliberately minimal: single-line scalar
  values (plain or quoted) plus one level of nested mapping for
  `metadata:`. Multi-line block scalars (`|` / `>`) are reported as an
  error rather than parsed — if your skills use those, use a full YAML
  parser. This is stated in the code, not hidden.
- The "when to use it" description check is a heuristic (looks for
  "when", "use when", "use this", "if you", "whenever"), not a semantic
  judgement — it is a warning, never an error.
- Only Markdown links `[text](path)` in the body are checked for
  existence; file paths mentioned in prose or code fences are not.
- Rules are pinned to the spec as published at
  https://agentskills.io/specification (updated 2026-08-04). If the spec
  changes, the constants at the top of `skill_lint.py` are the one place
  to update.

## 2-minute explainer

**Problem:** Agent Skills — the `SKILL.md` format every coding agent
is adopting this month — fail silently. A skill with an uppercase
`name`, a 1,500-character description, or a link to a file that does
not exist loads without an error and then either never triggers or
teaches the agent something wrong. Authors only discover this after
deployment, when the agent quietly ignores their skill.

**Approach:** I read the spec at agentskills.io and turned every hard
rule into a check: name format and length and directory match,
description presence and length, compatibility and metadata types,
frontmatter structure, body length, and every relative link in the body
resolved against the skill directory. The frontmatter parser is a small
hand-written one (stdlib only, no PyYAML dependency) that handles the
common shape — scalars plus one nested map — and reports anything
outside that shape instead of guessing. Findings carry a code, a
severity, and a file:line location, and the CLI reports text or JSON
with exit codes 0/1/2 so it drops straight into CI.

**Results:** On the three bundled example skills it reports exactly
what was planted — the valid one passes with 0 errors, the broken one
fails with 5 errors and 2 warnings, and the over-long one passes with
a single body-length warning. 25/25 unit tests pass, including CLI
behaviour and exit codes.

**Limits:** The minimal YAML parser rejects block scalars instead of
parsing them, the "when" description check is a keyword heuristic, and
only Markdown links are checked — paths in prose or code fences are
not. The rules are pinned to the August 2026 spec, so a spec change
needs a constants update.
