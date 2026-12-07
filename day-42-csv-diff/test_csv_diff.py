#!/usr/bin/env python3
"""Tests for csv_diff.py — run with: python -m unittest test_csv_diff -v"""

import json
import tempfile
import unittest
from pathlib import Path

from csv_diff import DiffError, diff_csvs, format_text, main


def _write(tmp, name, text):
    p = Path(tmp) / name
    p.write_text(text, encoding="utf-8")
    return p


class TestDiffBasics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _pair(self, a, b):
        return (_write(self.dir, "a.csv", a),
                _write(self.dir, "b.csv", b))

    def test_identical_files(self):
        a, b = self._pair("id,name\n1,Ann\n2,Bo\n", "id,name\n1,Ann\n2,Bo\n")
        r = diff_csvs(a, b, key="id")
        self.assertEqual(r["summary"],
                         {"rows_before": 2, "rows_after": 2, "added": 0,
                          "removed": 0, "changed": 0, "unchanged": 2})

    def test_added_removed_changed(self):
        a, b = self._pair(
            "id,name,price\n1,Ann,10\n2,Bo,20\n3,Cy,30\n",
            "id,name,price\n1,Ann,10\n2,Bo,25\n4,Di,40\n")
        r = diff_csvs(a, b, key="id")
        s = r["summary"]
        self.assertEqual((s["added"], s["removed"], s["changed"],
                          s["unchanged"]), (1, 1, 1, 1))
        self.assertEqual(r["added"][0]["key"], "4")
        self.assertEqual(r["removed"][0]["key"], "3")
        self.assertEqual(r["changed"][0]["key"], "2")
        self.assertEqual(r["changed"][0]["changes"],
                         [{"column": "price", "before": "20",
                           "after": "25"}])

    def test_row_order_does_not_matter(self):
        a, b = self._pair("id,name\n1,Ann\n2,Bo\n",
                          "id,name\n2,Bo\n1,Ann\n")
        r = diff_csvs(a, b, key="id")
        self.assertEqual(r["summary"]["unchanged"], 2)

    def test_multiple_cells_changed_in_one_row(self):
        a, b = self._pair("id,name,price,stock\n1,Ann,10,5\n",
                          "id,name,price,stock\n1,Ann,12,3\n")
        r = diff_csvs(a, b, key="id")
        self.assertEqual(len(r["changed"][0]["changes"]), 2)
        self.assertEqual([c["column"] for c in r["changed"][0]["changes"]],
                         ["price", "stock"])

    def test_column_only_in_one_file_reported_not_compared(self):
        a, b = self._pair("id,name\n1,Ann\n",
                          "id,name,tag\n1,Ann,x\n")
        r = diff_csvs(a, b, key="id")
        self.assertEqual(r["columns"]["only_in_after"], ["tag"])
        self.assertEqual(r["summary"]["unchanged"], 1)

    def test_key_column_itself_never_listed_as_change(self):
        a, b = self._pair("id,name\n1,Ann\n", "id,name\n1,Ann\n")
        r = diff_csvs(a, b, key="id")
        self.assertEqual(r["changed"], [])

    def test_ignore_columns(self):
        a, b = self._pair("id,name,ts\n1,Ann,2026-01-01\n",
                          "id,name,ts\n1,Ann,2026-12-07\n")
        r = diff_csvs(a, b, key="id", ignore_columns=["ts"])
        self.assertEqual(r["summary"]["unchanged"], 1)
        r2 = diff_csvs(a, b, key="id")
        self.assertEqual(r2["summary"]["changed"], 1)

    def test_ignore_unknown_column_is_error(self):
        a, b = self._pair("id,name\n1,Ann\n", "id,name\n1,Ann\n")
        with self.assertRaises(DiffError):
            diff_csvs(a, b, key="id", ignore_columns=["nope"])

    def test_case_insensitive(self):
        a, b = self._pair("id,name\n1,Ann\n", "id,name\n1,ANN\n")
        self.assertEqual(diff_csvs(a, b, key="id",
                                   case_insensitive=True)
                         ["summary"]["unchanged"], 1)
        self.assertEqual(diff_csvs(a, b, key="id")
                         ["summary"]["changed"], 1)

    def test_numeric_tolerance(self):
        a, b = self._pair("id,price\n1,9.99\n", "id,price\n1,10.00\n")
        self.assertEqual(diff_csvs(a, b, key="id", tolerance=0.02)
                         ["summary"]["unchanged"], 1)
        self.assertEqual(diff_csvs(a, b, key="id", tolerance=0.001)
                         ["summary"]["changed"], 1)
        # Tolerance must not mask non-numeric differences.
        c, d = self._pair("id,name\n1,Ann\n", "id,name\n1,Bob\n")
        self.assertEqual(diff_csvs(c, d, key="id", tolerance=0.5)
                         ["summary"]["changed"], 1)

    def test_missing_key_column_is_error(self):
        a, b = self._pair("id,name\n1,Ann\n", "code,name\n1,Ann\n")
        with self.assertRaises(DiffError):
            diff_csvs(a, b, key="id")

    def test_duplicate_key_is_error(self):
        a, b = self._pair("id,name\n1,Ann\n1,Bo\n", "id,name\n1,Ann\n")
        with self.assertRaises(DiffError):
            diff_csvs(a, b, key="id")

    def test_empty_key_is_error(self):
        a, b = self._pair("id,name\n,Ann\n", "id,name\n1,Ann\n")
        with self.assertRaises(DiffError):
            diff_csvs(a, b, key="id")

    def test_missing_file_is_error(self):
        with self.assertRaises(DiffError):
            diff_csvs(Path(self.dir) / "nope.csv",
                      Path(self.dir) / "also-nope.csv", key="id")

    def test_empty_file_is_error(self):
        a, b = self._pair("", "id,name\n1,Ann\n")
        with self.assertRaises(DiffError):
            diff_csvs(a, b, key="id")

    def test_bom_header_is_handled(self):
        a = _write(self.dir, "a.csv", "﻿id,name\n1,Ann\n")
        b = _write(self.dir, "b.csv", "id,name\n1,Ann\n")
        r = diff_csvs(a, b, key="id")
        self.assertEqual(r["summary"]["unchanged"], 1)

    def test_quoted_cells_with_commas(self):
        a, b = self._pair('id,note\n1,"hello, world"\n',
                          'id,note\n1,"hello, world!"\n')
        r = diff_csvs(a, b, key="id")
        self.assertEqual(r["changed"][0]["changes"][0]["after"],
                         "hello, world!")


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_exit_0_identical_1_different_2_error(self):
        same = _write(self.dir, "s.csv", "id,name\n1,Ann\n")
        diff = _write(self.dir, "d.csv", "id,name\n1,Bob\n")
        self.assertEqual(main([str(same), str(same), "--key", "id"]), 0)
        self.assertEqual(main([str(same), str(diff), "--key", "id"]), 1)
        self.assertEqual(main([str(same), str(diff), "--key", "nope"]), 2)

    def test_json_output_parses_and_matches_text_counts(self):
        a = _write(self.dir, "a.csv", "id,name\n1,Ann\n2,Bo\n")
        b = _write(self.dir, "b.csv", "id,name\n1,Ann\n3,Cy\n")
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([str(a), str(b), "--key", "id", "--json"])
        self.assertEqual(code, 1)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["summary"]["added"], 1)
        self.assertEqual(data["summary"]["removed"], 1)

    def test_text_output_marks_added_removed_changed(self):
        a = _write(self.dir, "a.csv", "id,name\n1,Ann\n2,Bo\n")
        b = _write(self.dir, "b.csv", "id,name\n1,Ann\n2,Bob\n3,Cy\n")
        r = diff_csvs(a, b, key="id")
        text = format_text(r)
        self.assertIn("+ 3:", text)
        self.assertIn("~ 2: name: 'Bo' -> 'Bob'", text)
        self.assertIn("1 added, 0 removed, 1 changed, 1 unchanged", text)


if __name__ == "__main__":
    unittest.main()
