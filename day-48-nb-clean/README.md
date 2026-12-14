# Day 48 — nb-clean: Jupyter Notebook Output Stripper (Day C: community / open-source)

A stdlib-only CLI that strips outputs and execution metadata from
Jupyter notebooks so they commit cleanly to git — code and markdown
only, outputs regenerated on demand.

## The problem

A notebook committed with its outputs is a diff nightmare. A one-line
code change re-renders as hundreds of changed lines (base64 plots,
execution counts, widget state), merge conflicts become unreadable,
and repos bloat with megabytes of PNGs nobody reviews. The standard
fix is to commit clean notebooks and let outputs be regenerated — but
doing that by hand (Clear All Outputs, remember to do it every time,
before every commit) is exactly the kind of step humans forget. This
tool makes it one command, and a CI gate makes it automatic.

## Who would use it, and why

- **Anyone who commits notebooks to git** — students, data scientists,
  researchers, GSoC contributors: their diffs become reviewable
  (a code change shows as a code change) and their repos stop
  ballooning with embedded images.
- **Teams that review notebook PRs** — reviewers can actually read the
  diff instead of scrolling past 500 lines of base64.
- **CI pipelines** — `--check` fails the build on a dirty notebook,
  so a forgotten Clear All Outputs is caught before merge, not after.
- **Open-source maintainers** — a one-line pre-commit hook (below)
  keeps every contributed notebook clean without teaching every
  contributor the habit.

It is stdlib-only on purpose: no `nbformat`, no `nbconvert`, no pip
install — clone it and run it anywhere Python exists.

## What it does

    python nb_clean.py notebook.ipynb            # report only, writes nothing
    python nb_clean.py --check notebooks/ -r     # CI gate: exit 1 if dirty
    python nb_clean.py --in-place notebook.ipynb # strip, in place
    python nb_clean.py -r --in-place notebooks/  # strip a whole folder
    python nb_clean.py --output clean/ -r notebooks/
    python nb_clean.py --json --check notebooks/ # machine-readable report

By default it strips, per notebook:

- every cell output (stdout, results, plots, errors)
- every code cell's `execution_count` (set to null)
- all cell metadata
- notebook-level metadata except `kernelspec` and `language_info`
  (so the notebook still opens with the right kernel)
- Jupyter widget state, notebook-level and inside outputs

It never touches cell source, cell order, cell types, `nbformat` /
`nbformat_minor`, `kernelspec`, or `language_info`. A cleaned notebook
opens in Jupyter exactly as before — it just has no outputs until you
run it.

Safety, because this tool rewrites files:

- Default mode only **reports** what would change and writes nothing.
- `--in-place` rewrites a file only if cleaning actually changes it.
- `--output DIR` writes cleaned copies elsewhere; originals untouched.
- `--check` exits 1 on dirty notebooks, 0 on clean ones, 2 on errors.
- Invalid JSON, a missing `cells` list, or a missing file is a loud
  exit-2 error, never a silent skip. Non-`.ipynb` files are refused,
  directories need `--recursive`.

Granular flags: `--keep-outputs` (strip counts/metadata only),
`--keep-counts`, `--keep-metadata`, `--keep-widget-state`.

## Results (actually run, 2026-12-13)

On the synthetic example notebook (`examples/messy.ipynb` — 3 cells,
labelled synthetic, with a fake base64 plot payload):

    $ python nb_clean.py examples/messy.ipynb
    examples/messy.ipynb: 1460 -> 666 B (794 B saved, 54.4%),
    3 outputs removed, 1 execution counts cleared,
    4 metadata entries removed, 2 widget states removed

`--check` on the messy file exits 1; `--check` on the cleaned copy
(`examples/cleaned/messy.ipynb`) exits 0 and reports "already clean".
Cell source is byte-identical before and after; `kernelspec` is kept.
Full report: `examples/cleaned_report.txt`.

## How to run

```bash
python -m unittest test_nb_clean -v  # 20 tests, stdlib only
python nb_clean.py --check examples/messy.ipynb   # exit 1: dirty
python nb_clean.py --output examples/cleaned/ examples/messy.ipynb
python nb_clean.py --check examples/cleaned/messy.ipynb  # exit 0: clean
```

Use it as a pre-commit hook (`.pre-commit-config.yaml`):

```yaml
repos:
  - repo: local
    hooks:
      - id: nb-clean
        name: nb-clean
        entry: python path/to/nb_clean.py --check
        language: system
        files: \.ipynb$
```

Or as a git hook — clean notebooks before they are committed:

```bash
python nb_clean.py -r --in-place notebooks/ && git add notebooks/
```

## Limits

- JSON re-serialisation uses `indent=1`, so a notebook saved by
  Jupyter with different indentation will be reformatted even if it
  was already semantically clean. `--check` compares parsed content,
  not bytes, so it does not false-positive on that — but a first
  `--in-place` run may still rewrite formatting. Run it once, commit,
  and later runs are no-ops.
- It strips outputs, it does not execute anything: a cleaned notebook
  has no results until you run it again. That is the point, but it
  means this is the wrong tool if you need outputs *in* the repo
  (e.g. a rendered report notebook — keep those in a separate folder
  and don't clean them).
- No `.ipynb` diff/merge support and no handling of notebook formats
  older than nbformat 4 with a `cells` list; anything without a
  `cells` list is rejected with exit 2.
- Widget state is removed by default, so interactive widgets lose
  their saved state (they rebuild on run). Pass
  `--keep-widget-state` if you need to preserve it.

## 2-minute explainer

**Problem:** notebooks committed with outputs make git diffs
unreadable and repos bloated — a one-line code change shows up as
hundreds of lines of base64 images and execution counts.

**Approach:** I built a stdlib-only CLI that parses a notebook as
JSON, drops every output, execution count, cell-metadata entry and
widget-state blob, keeps only `kernelspec` and `language_info` at the
top level, and leaves all source untouched. It reports before it
writes anything, has a `--check` mode for CI, and refuses bad input
loudly instead of skipping it silently.

**Results:** on the synthetic example notebook it cut the file from
1,460 to 666 bytes (54.4% saved), removing 3 outputs, 1 execution
count, 4 metadata entries and 2 widget states, with cell source
byte-identical. `--check` exits 1 on the dirty file and 0 on the
cleaned copy, and 20/20 tests pass — including idempotence (a second
in-place run changes nothing) and the guarantee that the input dict
is never mutated.

**Limits:** it reformats to `indent=1`, it doesn't execute anything
(cleaned notebooks need re-running to show results), and it strips
widget state by default. The takeaway is the safety model as much as
the stripping: report first, write only on request, fail loudly.

## Contributing

Issues and pull requests are welcome. Please keep it stdlib-only,
add a test for any new behaviour, and run the full suite before
submitting:

```bash
python -m unittest test_nb_clean -v
```

## Licence

MIT — see `LICENSE`. Copyright (c) 2026 Aarambh Maan Shrestha.
