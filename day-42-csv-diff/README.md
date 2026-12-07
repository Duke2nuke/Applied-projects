# Day 42 — csv-diff: Diff Two CSV Files by Key Column (Day C: community / open-source)

A stdlib-only CLI that answers the question every data person has
asked after an export changed: *what actually changed between these
two CSVs?* Give it `before.csv` and `after.csv` plus the column that
identifies a row, and it reports rows added, rows removed, and — cell
by cell — exactly what changed in each surviving row. No
dependencies, no pandas, no uploading your data anywhere.

## Who would use this, and why

- **Data analysts and data engineers** comparing yesterday's export
  with today's: which products were added, which disappeared, which
  prices moved. A plain `diff` on CSV text drowns you in whole-line
  noise and breaks when rows are reordered; this diffs by key, so
  row order does not matter and a price change shows as one cell,
  not a deleted-plus-added row.
- **Anyone reviewing a data migration or a sync job** — run it in CI
  with exit code 1 on differences and fail the pipeline when an
  export drifts unexpectedly.
- **Developers debugging "it worked on staging"** — diff the
  staging and production exports of the same table and see the real
  rows that differ, with `--ignore-columns updated_at` to silence
  the timestamp churn every export has.
- **Students and open-source contributors** working with CSV
  datasets: it is a one-file, dependency-free tool you can read end
  to end in ten minutes and extend.

## What it does

`csv_diff.py` — parser, differ, and two output formats:

- **Key-based diff** — rows are matched on `--key` (e.g. `id`),
  so reordered rows are not reported as changes. Added rows get a
  `+`, removed rows a `-`, changed rows a `~` with each changed
  cell shown as `column: 'old' -> 'new'`.
- **Column awareness** — columns present in only one file are
  reported, not silently compared; the key column itself is never
  listed as a change.
- **Noise controls** — `--ignore-columns` skips churn columns such
  as timestamps, `--case-insensitive` ignores case, and
  `--tolerance` treats numbers within a distance as equal (so a
  `9.99` vs `10.00` rounding wobble is not a "change" when you do
  not want it to be).
- **Loud errors, not silent wrong answers** — duplicate keys, an
  empty key, a missing key column, a missing file, or an empty file
  all fail with exit code 2 and a message naming the file and the
  row. A UTF-8 BOM in the header is handled.
- **Script-friendly** — exit 0 identical, 1 differences found,
  2 error; `--json` prints the full structured diff for pipelines.

## How to run

```bash
# No dependencies — Python 3.9+ standard library only.
python csv_diff.py samples/before.csv samples/after.csv --key id

# Silence timestamp churn (the realistic way to use it)
python csv_diff.py samples/before.csv samples/after.csv --key id --ignore-columns updated_at

# Machine-readable output (for scripts / CI)
python csv_diff.py before.csv after.csv --key id --json

# Ignore small numeric wobbles
python csv_diff.py before.csv after.csv --key id --tolerance 0.01

# Run the tests
python -m unittest test_csv_diff -v
```

## Example

The sample files are a synthetic product inventory (4 rows each,
before/after a week's changes — clearly labelled demo data).

```
$ python csv_diff.py samples/before.csv samples/after.csv --key id --ignore-columns updated_at
Diff: samples/before.csv -> samples/after.csv (key: id)
Rows: 4 before, 4 after — 1 added, 1 removed, 2 changed, 1 unchanged
Columns only in after: category
Ignored columns: updated_at
+ P005: id=P005, name=Widget E, price=5.49, stock=200, updated_at=2026-12-07, category=Widgets
- P004: id=P004, name=Gadget D, price=49.00, stock=10, updated_at=2026-12-01
~ P001: stock: '120' -> '110'
~ P002: price: '14.50' -> '15.99'
```

Without `--ignore-columns updated_at` the same run reports 3
changed rows instead of 2, because the timestamp moved on every
row — which is exactly why the flag exists. The full output of both
runs is in `examples/example_output.txt` (actually produced by
running the CLI, 7 Dec 2026).

## Results (actually run, 7 Dec 2026)

- **Tests: 20/20 pass** (stdlib `unittest`, ~0.01 s), including:
  identical files, added/removed/changed rows, row-order
  independence, multiple cells changed in one row, columns present
  in only one file, `--ignore-columns` (and an error for an unknown
  ignored column), case-insensitivity, numeric tolerance (including
  that it does not mask non-numeric differences), duplicate keys,
  empty keys, missing key column, missing file, empty file, BOM
  headers, quoted cells containing commas, and CLI exit codes
  0/1/2 plus `--json` output that parses.
- **Sample diff (actually run):** 4 rows before, 4 after — 1 added
  (P005), 1 removed (P004), 2 changed ignoring timestamps (P001
  stock 120 -> 110, P002 price 14.50 -> 15.99), 1 unchanged (P003);
  `category` reported as a column only in the after file. Exit 1,
  as designed. Diffing a file against itself: 0 differences, exit 0.
- **No bugs found by tests during the build** — the first
  implementation passed all 20 tests as written. (The tests were
  written from the spec before the CLI run, so the sample numbers
  above are the independent check, not the test suite agreeing
  with itself.)

## Limits

- **One key column** — composite keys (e.g. `store + sku`) are not
  supported; concatenate them into a single column first.
- **Whole-file in memory** — both files are loaded as dicts, so a
  multi-gigabyte CSV will use a lot of RAM. Fine for the exports
  this is built for; not a big-data tool.
- **String comparison by default** — `10` and `10.0` are different
  cells unless `--tolerance` is given, and `2026-12-01` vs
  `01/12/2026` are different dates, not the same one reformatted.
- **No fuzzy matching** — a row whose key changed (e.g. a product
  re-numbered) shows as one removal plus one addition, not as a
  rename. Keys are the identity; if the key moves, the tool cannot
  know it is the same row.

## 2-minute explainer

**Problem:** when a CSV export changes, `diff` on the raw text is
nearly useless — reordered rows look like deletions and additions,
and one changed cell makes the whole line look different, so you
cannot tell what actually moved. **Approach:** I wrote a
stdlib-only CLI that loads both files with `csv.DictReader`,
indexes rows by a `--key` column (erroring loudly on duplicate or
empty keys instead of guessing), then walks the union of keys:
rows only in the new file are added, only in the old file removed,
and rows in both are compared cell by cell on the columns both
files share, with `--ignore-columns` for timestamp churn,
`--case-insensitive`, and a `--tolerance` for numeric wobble.
Output is a `+`/`-`/`~` text report or `--json`, with exit codes
0/1/2 so CI can gate on it. **Results:** 20/20 tests pass; on the
sample inventory it finds exactly the planted changes — P005 added,
P004 removed, P001 stock 120 -> 110, P002 price 14.50 -> 15.99 —
and ignoring the timestamp column drops the changed count from 3
to the true 2. **Limits:** single key column only, both files
loaded into memory, string comparison by default (use
`--tolerance` for numbers), and a re-keyed row looks like a
remove-plus-add, not a rename.

## Contributing

This is MIT-licensed open source. The most useful contributions
are composite-key support (`--key store,sku`), a streaming mode
for very large files, and a `--format` option for dates so
`2026-12-01` and `01/12/2026` compare equal. Run
`python -m unittest test_csv_diff -v` before opening a PR; keep
the tool dependency-free.

## License

MIT — see `LICENSE`.
