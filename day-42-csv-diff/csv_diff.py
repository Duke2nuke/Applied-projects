#!/usr/bin/env python3
"""csv_diff.py — Diff two CSV files by a key column.

Usage:
    python csv_diff.py before.csv after.csv --key id
    python csv_diff.py before.csv after.csv --key id --json
    python csv_diff.py before.csv after.csv --key id --ignore-columns updated_at
    python csv_diff.py before.csv after.csv --key id --tolerance 0.01

Exit codes: 0 = identical (on compared columns), 1 = differences found,
2 = error (missing file, missing key column, duplicate keys, ...).

Standard library only.
"""

import argparse
import csv
import json
import sys
from pathlib import Path


class DiffError(Exception):
    """Raised for any input problem (exit code 2)."""


def _read_csv(path):
    """Read a CSV file. Returns (fieldnames, list of row dicts)."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise DiffError(f"{path}: file is empty")
            rows = list(reader)
    except FileNotFoundError:
        raise DiffError(f"{path}: file not found")
    except UnicodeDecodeError as exc:
        raise DiffError(f"{path}: not valid UTF-8 ({exc})")
    return reader.fieldnames, rows


def _values_equal(a, b, *, case_insensitive=False, tolerance=None):
    """Compare two cell strings, optionally ignoring case or numeric noise."""
    if a is None:
        a = ""
    if b is None:
        b = ""
    if case_insensitive:
        a, b = a.lower(), b.lower()
    if a == b:
        return True
    if tolerance is not None:
        try:
            return abs(float(a) - float(b)) <= tolerance
        except (TypeError, ValueError):
            return False
    return False


def diff_csvs(path_a, path_b, *, key, ignore_columns=(),
              case_insensitive=False, tolerance=None):
    """Diff two CSV files. Returns a dict describing the differences.

    Raises DiffError on bad input.
    """
    cols_a, rows_a = _read_csv(path_a)
    cols_b, rows_b = _read_csv(path_b)

    if key not in cols_a:
        raise DiffError(f"{path_a}: key column {key!r} not found "
                        f"(columns: {', '.join(cols_a)})")
    if key not in cols_b:
        raise DiffError(f"{path_b}: key column {key!r} not found "
                        f"(columns: {', '.join(cols_b)})")

    ignored = set(ignore_columns)
    unknown_ignored = ignored - set(cols_a) - set(cols_b)
    if unknown_ignored:
        raise DiffError("--ignore-columns names unknown column(s): "
                        + ", ".join(sorted(unknown_ignored)))

    def index(rows, path):
        by_key = {}
        for n, row in enumerate(rows, start=2):  # line 1 is the header
            k = row.get(key)
            if k is None or k == "":
                raise DiffError(f"{path}: row {n} has an empty key value")
            if k in by_key:
                raise DiffError(f"{path}: duplicate key {k!r} "
                                f"(rows {by_key[k][0]} and {n})")
            by_key[k] = (n, row)
        return by_key

    map_a = index(rows_a, path_a)
    map_b = index(rows_b, path_b)

    common_cols = [c for c in cols_a if c in cols_b and c not in ignored]
    only_a_cols = [c for c in cols_a if c not in cols_b]
    only_b_cols = [c for c in cols_b if c not in cols_a]

    added, removed, changed, unchanged = [], [], [], []
    for k in sorted(set(map_a) | set(map_b)):
        if k not in map_a:
            added.append({"key": k, "row": map_b[k][1]})
        elif k not in map_b:
            removed.append({"key": k, "row": map_a[k][1]})
        else:
            cell_changes = []
            for col in common_cols:
                if col == key:
                    continue
                old = map_a[k][1].get(col, "")
                new = map_b[k][1].get(col, "")
                if not _values_equal(old, new,
                                    case_insensitive=case_insensitive,
                                    tolerance=tolerance):
                    cell_changes.append({"column": col,
                                         "before": old, "after": new})
            if cell_changes:
                changed.append({"key": k, "changes": cell_changes})
            else:
                unchanged.append(k)

    return {
        "files": {"before": str(path_a), "after": str(path_b)},
        "key": key,
        "columns": {
            "common": common_cols,
            "only_in_before": only_a_cols,
            "only_in_after": only_b_cols,
            "ignored": sorted(ignored),
        },
        "summary": {
            "rows_before": len(rows_a),
            "rows_after": len(rows_b),
            "added": len(added),
            "removed": len(removed),
            "changed": len(changed),
            "unchanged": len(unchanged),
        },
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged_keys": unchanged,
    }


def format_text(result):
    """Render the diff as a human-readable report."""
    s = result["summary"]
    cols = result["columns"]
    lines = [
        f"Diff: {result['files']['before']} -> {result['files']['after']} "
        f"(key: {result['key']})",
        f"Rows: {s['rows_before']} before, {s['rows_after']} after — "
        f"{s['added']} added, {s['removed']} removed, "
        f"{s['changed']} changed, {s['unchanged']} unchanged",
    ]
    if cols["only_in_before"]:
        lines.append("Columns only in before: "
                     + ", ".join(cols["only_in_before"]))
    if cols["only_in_after"]:
        lines.append("Columns only in after: "
                     + ", ".join(cols["only_in_after"]))
    if cols["ignored"]:
        lines.append("Ignored columns: " + ", ".join(cols["ignored"]))
    for row in result["added"]:
        cells = ", ".join(f"{k}={v}" for k, v in row["row"].items()
                          if v not in (None, ""))
        lines.append(f"+ {row['key']}: {cells}")
    for row in result["removed"]:
        cells = ", ".join(f"{k}={v}" for k, v in row["row"].items()
                          if v not in (None, ""))
        lines.append(f"- {row['key']}: {cells}")
    for row in result["changed"]:
        parts = ", ".join(
            f"{c['column']}: {c['before']!r} -> {c['after']!r}"
            for c in row["changes"])
        lines.append(f"~ {row['key']}: {parts}")
    if s["added"] + s["removed"] + s["changed"] == 0:
        lines.append("No differences.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Diff two CSV files by a key column.")
    parser.add_argument("before", help="CSV file: the old version")
    parser.add_argument("after", help="CSV file: the new version")
    parser.add_argument("--key", required=True,
                        help="column that identifies a row (e.g. id)")
    parser.add_argument("--ignore-columns", default="",
                        help="comma-separated columns to skip comparing")
    parser.add_argument("--case-insensitive", action="store_true",
                        help="ignore case when comparing cell values")
    parser.add_argument("--tolerance", type=float, default=None,
                        help="treat numbers within this distance as equal")
    parser.add_argument("--json", action="store_true",
                        help="print the diff as JSON instead of text")
    args = parser.parse_args(argv)

    ignore = [c.strip() for c in args.ignore_columns.split(",") if c.strip()]
    try:
        result = diff_csvs(Path(args.before), Path(args.after),
                           key=args.key, ignore_columns=ignore,
                           case_insensitive=args.case_insensitive,
                           tolerance=args.tolerance)
    except DiffError as exc:
        print(f"csv-diff: error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_text(result), end="")
    return 1 if (result["summary"]["added"]
                 or result["summary"]["removed"]
                 or result["summary"]["changed"]
                 or result["columns"]["only_in_before"]
                 or result["columns"]["only_in_after"]) else 0


if __name__ == "__main__":
    sys.exit(main())
