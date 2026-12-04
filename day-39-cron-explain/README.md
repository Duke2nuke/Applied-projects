# Day 39 — cron-explain: Cron Expressions in Plain English (Day C: community / open-source)

A small CLI that answers the question every developer has googled at
least once: *what does this cron expression actually do, and when does
it run next?* Give it `0 9 * * MON-FRI` and it tells you, in one
sentence, "At 09:00, on Monday to Friday" — then lists the next run
times so you can check it against what you meant. No dependencies,
no network, no install step beyond Python itself.

## Who would use this, and why

- **Anyone writing a cron job or a scheduled GitHub Action / CI job**
  who wants to sanity-check the schedule before it silently runs at
  the wrong time (or never runs at all — `0 0 31 2 *` is a real
  mistake this tool catches with a clear error instead of silence).
- **Code reviewers** pasting a schedule from a PR into a terminal to
  see what it means, instead of decoding five fields by hand.
- **Students and new DevOps/SRE engineers** learning cron: the
  explanation spells out the one rule everyone gets wrong — when
  both day-of-month and day-of-week are restricted, cron runs when
  **either** matches, not both.
- **Scripts and CI gates**: `--json` output and exit code 2 on an
  invalid expression make it usable as a validator in a pipeline
  ("fail the build if this schedule string is nonsense").

## What it does

`cron_explain.py` — parser, explainer, and next-run calculator:

- **Parsing** — five fields (minute, hour, day-of-month, month,
  day-of-week) with `*`, steps (`*/15`, `0-23/2`), ranges (`9-17`),
  lists (`1,15`), and names (`JAN`, `MON-FRI`, case-insensitive).
  Sunday is both `0` and `7`. Aliases `@yearly`, `@monthly`,
  `@weekly`, `@daily`, `@midnight`, `@hourly` are supported;
  `@reboot` is rejected with an explanation (it has no recurring
  schedule to list).
- **Plain-English explanation** — one sentence per schedule, e.g.
  `*/15 * * * *` -> "Every 15 minutes.", `0 0 29 2 *` -> "At 00:00,
  on the 29th, in February."
- **Next run times** — the next N runs strictly after a start time
  (default: now), computed day-by-day so sparse schedules such as
  29 February are instant. A schedule with no run within ~4 years
  (e.g. 31 February) fails loudly with exit code 2 instead of
  hanging.
- **Correct day rule** — implements the standard cron semantics:
  both day fields restricted means *either* matches; one restricted
  means that one decides; neither means every day.

## How to run

```bash
# No dependencies — Python 3.9+ standard library only.
python cron_explain.py "0 9 * * MON-FRI"

# Start from a given time, list more runs
python cron_explain.py "*/15 * * * *" --from "2026-12-04 08:00" --count 5

# Machine-readable output (for scripts / CI)
python cron_explain.py "@daily" --json

# Run the tests
python -m unittest test_cron_explain -v
```

## Example

```
$ python cron_explain.py "0 9 * * MON-FRI" --from "2026-12-04 08:00" --count 5
Expression: 0 9 * * MON-FRI
Runs:       At 09:00, on Monday to Friday.
Next runs (from 2026-12-04 08:00):
  2026-12-04 09:00 Friday
  2026-12-07 09:00 Monday
  2026-12-08 09:00 Tuesday
  2026-12-09 09:00 Wednesday
  2026-12-10 09:00 Thursday
```

More examples — including the leap-day case, the day-of-month /
day-of-week OR rule, and `--json` output — are in
`examples/example_output.txt` (all output actually produced by
running the CLI, 4 Dec 2026).

## Results (actually run, 4 Dec 2026)

- **Tests: 29/29 pass** (stdlib `unittest`, ~0.01 s), including:
  parsing of names/steps/lists/aliases, the Sunday 0-vs-7 alias,
  out-of-range and malformed expressions, exact explanation strings,
  next-run dates that skip weekends, the leap-day next run
  (2028-02-29), the day-of-month/day-of-week OR rule, and the
  impossible-schedule error (31 February).
- **Bugs the tests caught during the build:** month names were
  off by one (values 1-12 indexed into a 0-based list), `*` in
  day-of-week expanded to 8 values (7 not folded to Sunday), and
  "Monday," with a trailing comma was not pluralised. All three
  fixed and covered by tests.
- **One real design fix during the build:** the first next-run
  implementation stepped minute by minute with a single 4-year
  budget, so asking for 2 runs of `0 0 29 2 *` failed — the second
  leap day is more than 4 years after the start. Rewrote it to walk
  day by day with a fresh ~4-year window per run; the same query now
  answers in 0.06 s.

## Limits

- **Five-field cron only** — no seconds field, no `L`/`W`/`#`
  extensions (Quartz-style), and no wrapping ranges such as
  `FRI-MON` (start must be <= end).
- **Naive local times** — times are in the machine's local timezone;
  there is no timezone flag and no DST handling, so a run scheduled
  across a DST change may be off by an hour on that one day.
- **The explanation is a summary, not a spec** — for a complicated
  field list it prints the values rather than a fully natural
  sentence; the next-run list is the authoritative check.
- **`@reboot` is refused** — it runs once when the daemon starts,
  so there is no recurring schedule to explain.

## 2-minute explainer

**Problem:** cron expressions are five cryptic fields, and a wrong
one fails silently — your backup runs at the wrong hour for months,
or a schedule like 31 February never runs at all and nothing tells
you. **Approach:** I wrote a stdlib-only parser for the five fields
with steps, ranges, lists, month/weekday names and the `@daily`-style
aliases, then two things on top of it: an explainer that turns the
parsed sets into one plain-English sentence, and a next-run
calculator that walks day by day — checking the month and the
day-of-month/day-of-week rule once per day, then emitting that day's
matching times — so even a leap-day schedule answers instantly.
The day rule follows real cron semantics: if both day fields are
restricted, the job runs when either matches. **Results:** 29/29
tests pass, including exact explanation strings, weekend-skipping
next runs, the 2028 leap-day run, and a loud error for impossible
schedules; the tests caught three real bugs during the build
(off-by-one month names, Sunday counted twice, comma pluralisation)
and one design flaw (a single 4-year search budget that broke
multi-run leap-day queries). **Limits:** five-field cron only, no
seconds or Quartz extensions, naive local times with no DST
handling, and `@reboot` is refused because it has no recurring
schedule.

## Contributing

This is MIT-licensed open source. The most useful contributions are
more explanation test cases (weird-but-valid schedules and their
expected sentences), a `--timezone` flag, and Quartz-style `L`/`W`
support. Run `python -m unittest test_cron_explain -v` before
opening a PR; keep the tool dependency-free.

## License

MIT — see `LICENSE`.
