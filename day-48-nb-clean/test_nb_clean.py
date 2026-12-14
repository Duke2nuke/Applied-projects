"""Tests for nb-clean. Run: python -m unittest test_nb_clean -v"""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from nb_clean import (NotebookError, clean_notebook, collect_paths,
                      dump_notebook, process_file)


def messy_notebook():
    """A small synthetic notebook with everything nb-clean strips.

    All content is synthetic and labelled as such; the base64 blob is
    a fake plot payload, not a real image.
    """
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {"collapsed": True},
                "source": ["# Synthetic demo notebook\n", "Some notes."],
            },
            {
                "cell_type": "code",
                "execution_count": 7,
                "metadata": {"scrolled": True, "tags": ["demo"]},
                "outputs": [
                    {"output_type": "stream", "name": "stdout",
                     "text": ["hello\n"]},
                    {"output_type": "execute_result",
                     "execution_count": 7,
                     "metadata": {},
                     "data": {"text/plain": ["42"],
                              "image/png": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}},
                    {"output_type": "display_data",
                     "metadata": {},
                     "data": {"application/vnd.jupyter.widget-state+json":
                              {"state": {}}}},
                ],
                "source": ["x = 6 * 7\n", "x"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["print('no outputs yet')"],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3",
                           "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
            "widgets": {"application/vnd.jupyter.widget-state+json":
                        {"state": {}}},
            "authors": [{"name": "Synthetic Author"}],
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


class TestCleanNotebook(unittest.TestCase):
    def test_strips_outputs_counts_and_metadata(self):
        nb = messy_notebook()
        cleaned, stats = clean_notebook(nb)
        code = [c for c in cleaned["cells"]
                if c["cell_type"] == "code"]
        self.assertEqual(code[0]["outputs"], [])
        self.assertIsNone(code[0]["execution_count"])
        self.assertEqual(code[0]["metadata"], {})
        self.assertEqual(stats["outputs_removed"], 3)
        self.assertEqual(stats["execution_counts_cleared"], 1)
        # cell metadata: markdown 1 + code 2 = 3, plus notebook "authors" 1.
        self.assertEqual(stats["metadata_entries_removed"], 4)

    def test_source_and_structure_preserved(self):
        nb = messy_notebook()
        cleaned, _ = clean_notebook(nb)
        self.assertEqual([c["source"] for c in cleaned["cells"]],
                         [c["source"] for c in nb["cells"]])
        self.assertEqual([c["cell_type"] for c in cleaned["cells"]],
                         ["markdown", "code", "code"])
        self.assertEqual(cleaned["nbformat"], 4)
        self.assertEqual(cleaned["nbformat_minor"], 5)
        self.assertEqual(cleaned["metadata"]["kernelspec"]["name"],
                         "python3")
        self.assertEqual(cleaned["metadata"]["language_info"]["name"],
                         "python")

    def test_widget_state_removed(self):
        _, stats = clean_notebook(messy_notebook())
        # 1 notebook-level + 1 inside an output.
        self.assertEqual(stats["widget_states_removed"], 2)

    def test_does_not_mutate_input(self):
        nb = messy_notebook()
        original = copy.deepcopy(nb)
        clean_notebook(nb)
        self.assertEqual(nb, original)

    def test_already_clean_notebook_is_a_noop(self):
        nb = messy_notebook()
        once, _ = clean_notebook(nb)
        twice, stats = clean_notebook(once)
        self.assertEqual(twice, once)
        self.assertEqual(stats["outputs_removed"], 0)
        self.assertEqual(stats["execution_counts_cleared"], 0)
        self.assertEqual(stats["metadata_entries_removed"], 0)

    def test_keep_outputs_keeps_results_but_drops_widget_state(self):
        cleaned, stats = clean_notebook(messy_notebook(),
                                        keep_outputs=True)
        code = [c for c in cleaned["cells"]
                if c["cell_type"] == "code"][0]
        self.assertEqual(len(code["outputs"]), 2)  # widget output dropped
        self.assertEqual(stats["outputs_removed"], 0)
        self.assertIsNone(code["execution_count"])  # counts still cleared

    def test_keep_counts_and_metadata(self):
        cleaned, stats = clean_notebook(messy_notebook(),
                                        keep_counts=True,
                                        keep_metadata=True)
        code = [c for c in cleaned["cells"]
                if c["cell_type"] == "code"][0]
        self.assertEqual(code["execution_count"], 7)
        self.assertEqual(code["metadata"], {"scrolled": True,
                                            "tags": ["demo"]})
        self.assertEqual(stats["execution_counts_cleared"], 0)
        self.assertEqual(stats["metadata_entries_removed"], 0)
        # Widget state is still removed unless explicitly kept.
        self.assertNotIn("widgets", cleaned["metadata"])

    def test_not_a_notebook_raises(self):
        with self.assertRaises(NotebookError):
            clean_notebook({"hello": "world"})
        with self.assertRaises(NotebookError):
            clean_notebook({"cells": [], })  # missing nbformat
        with self.assertRaises(NotebookError):
            clean_notebook({"cells": "nope", "nbformat": 4})

    def test_empty_notebook_is_clean(self):
        nb = {"cells": [], "metadata": {}, "nbformat": 4,
              "nbformat_minor": 0}
        cleaned, stats = clean_notebook(nb)
        self.assertEqual(cleaned["cells"], [])
        self.assertEqual(stats["cells"], 0)


class TestProcessFile(unittest.TestCase):
    def write_nb(self, directory, name="demo.ipynb", nb=None):
        path = Path(directory) / name
        path.write_text(dump_notebook(nb if nb is not None
                                      else messy_notebook()),
                        encoding="utf-8")
        return path

    def test_report_only_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_nb(tmp)
            before = path.read_bytes()
            res = process_file(path)
            self.assertTrue(res["ok"])
            self.assertTrue(res["changed"])
            self.assertGreater(res["bytes_saved"], 0)
            self.assertEqual(path.read_bytes(), before)

    def test_in_place_rewrites_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_nb(tmp)
            res = process_file(path, in_place=True)
            self.assertTrue(res["changed"])
            second = process_file(path, in_place=True)
            self.assertFalse(second["changed"])
            self.assertEqual(second["bytes_saved"], 0)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["cells"][1]["outputs"], [])

    def test_invalid_json_is_an_error_not_a_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.ipynb"
            path.write_text("{ not json", encoding="utf-8")
            res = process_file(path)
            self.assertFalse(res["ok"])
            self.assertIn("invalid JSON", res["error"])

    def test_missing_file_is_an_error(self):
        res = process_file(Path("/tmp/does-not-exist-nb-clean.ipynb"))
        self.assertFalse(res["ok"])
        self.assertIn("cannot read", res["error"])

    def test_output_dir_leaves_original_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_nb(tmp)
            before = path.read_bytes()
            res = process_file(path, output_dir=str(Path(tmp) / "clean"))
            self.assertTrue(res["changed"])
            self.assertEqual(path.read_bytes(), before)
            cleaned = json.loads(
                (Path(tmp) / "clean" / "demo.ipynb").read_text())
            self.assertEqual(cleaned["cells"][1]["outputs"], [])


class TestCollectPaths(unittest.TestCase):
    def test_directory_needs_recursive(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.ipynb").write_text("{}", encoding="utf-8")
            with self.assertRaises(NotebookError):
                collect_paths([tmp])
            found = collect_paths([tmp], recursive=True)
            self.assertEqual([p.name for p in found], ["a.ipynb"])

    def test_non_ipynb_file_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text("hi", encoding="utf-8")
            with self.assertRaises(NotebookError):
                collect_paths([str(path)])

    def test_missing_target_errors(self):
        with self.assertRaises(NotebookError):
            collect_paths(["/tmp/no-such-dir-nb-clean"])


class TestCLI(unittest.TestCase):
    def run_cli(self, *args, cwd=None):
        script = Path(__file__).parent / "nb_clean.py"
        return subprocess.run([sys.executable, str(script), *args],
                              capture_output=True, text=True, cwd=cwd)

    def test_check_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirty = Path(tmp) / "dirty.ipynb"
            dirty.write_text(dump_notebook(messy_notebook()),
                             encoding="utf-8")
            clean = Path(tmp) / "clean.ipynb"
            nb, _ = clean_notebook(messy_notebook())
            clean.write_text(dump_notebook(nb), encoding="utf-8")
            self.assertEqual(self.run_cli("--check", str(dirty))
                             .returncode, 1)
            self.assertEqual(self.run_cli("--check", str(clean))
                             .returncode, 0)
            self.assertEqual(self.run_cli("--check", str(dirty),
                                          str(clean)).returncode, 1)

    def test_cli_invalid_file_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.ipynb"
            bad.write_text("nope", encoding="utf-8")
            self.assertEqual(self.run_cli(str(bad)).returncode, 2)

    def test_cli_json_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.ipynb"
            path.write_text(dump_notebook(messy_notebook()),
                            encoding="utf-8")
            proc = self.run_cli("--json", str(path))
            self.assertEqual(proc.returncode, 0)
            report = json.loads(proc.stdout)
            self.assertEqual(report[0]["stats"]["outputs_removed"], 3)


if __name__ == "__main__":
    unittest.main()
