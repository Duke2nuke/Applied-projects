"""nb-clean: strip outputs and execution metadata from Jupyter notebooks.

The problem this solves is a git-hygiene one: a Jupyter notebook
committed with its outputs is a diff nightmare. A one-line code change
re-renders as hundreds of changed lines (base64 plots, execution
counts, widget state), merge conflicts become unreadable, and repos
bloat with megabytes of PNGs nobody reviews. The fix is to commit
clean notebooks — code and markdown only — and let outputs be
regenerated. nb-clean does that stripping, safely and repeatably.

What it strips, by default:
  * every cell output (stdout, results, plots, errors)
  * every code cell's execution_count (-> null)
  * cell metadata (all of it)
  * notebook-level metadata except kernelspec and language_info
    (so the notebook still opens with the right kernel)
  * Jupyter widget state, both notebook-level and inside outputs

What it never touches: cell source, cell order, cell types, nbformat /
nbformat_minor, kernelspec, language_info. A cleaned notebook opens
in Jupyter exactly as before — it just has no outputs until you run it.

Safety model (this matters — the tool rewrites your files):
  * By default it only REPORTS what would change and writes nothing.
  * --in-place rewrites a file only if cleaning actually changes it.
  * --check is a CI gate: exit 1 if any notebook is dirty, 0 if clean.
  * --output DIR writes cleaned copies elsewhere, originals untouched.
  * Invalid JSON, a missing "cells" list, or a missing file is a loud
    exit-2 error, never a silent skip.

Usage:
    python nb_clean.py notebook.ipynb            # report only
    python nb_clean.py --check notebooks/         # CI gate (needs -r for dirs)
    python nb_clean.py --in-place notebook.ipynb # strip, in place
    python nb_clean.py -r --in-place notebooks/  # strip a whole folder
    python nb_clean.py --output clean/ -r notebooks/
    python nb_clean.py --json --check notebooks/ # machine-readable report

Exit codes: 0 = clean / done, 1 = --check found dirty notebooks,
2 = unusable input (missing file, invalid JSON, not a notebook).
"""

import argparse
import json
import sys
from pathlib import Path

WIDGET_MIME = "application/vnd.jupyter.widget-state+json"

# Notebook-level metadata keys that are needed for the notebook to
# open correctly. Everything else (authors, widgets, colab links,
# execution info, ...) is dropped.
KEPT_NOTEBOOK_METADATA = ("kernelspec", "language_info")


class NotebookError(ValueError):
    """Raised when a file is not a usable Jupyter notebook."""


def _is_widget_output(output):
    """True if this output object carries Jupyter widget state."""
    if not isinstance(output, dict):
        return False
    data = output.get("data")
    return isinstance(data, dict) and WIDGET_MIME in data


def clean_notebook(nb, keep_outputs=False, keep_counts=False,
                   keep_metadata=False, keep_widget_state=False):
    """Return (cleaned_notebook, stats) without mutating the input.

    stats counts what was removed, so callers can report it honestly.
    """
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        raise NotebookError(
            "not a notebook: expected a JSON object with a 'cells' list")
    if "nbformat" not in nb:
        raise NotebookError("not a notebook: missing 'nbformat' field")

    stats = {
        "cells": len(nb["cells"]),
        "code_cells": 0,
        "outputs_removed": 0,
        "execution_counts_cleared": 0,
        "metadata_entries_removed": 0,
        "widget_states_removed": 0,
    }

    # Deep-copy via a JSON round trip: notebooks are JSON, so this is
    # exact, and it guarantees the input dict is never mutated.
    cleaned = json.loads(json.dumps(nb))

    # Notebook-level widget state lives under metadata.widgets.
    meta = cleaned.get("metadata")
    if isinstance(meta, dict):
        if "widgets" in meta and not keep_widget_state:
            del meta["widgets"]
            stats["widget_states_removed"] += 1
        if not keep_metadata:
            for key in list(meta):
                if key not in KEPT_NOTEBOOK_METADATA:
                    del meta[key]
                    stats["metadata_entries_removed"] += 1

    for cell in cleaned["cells"]:
        if not isinstance(cell, dict):
            continue
        if cell.get("cell_type") == "code":
            stats["code_cells"] += 1
            if not keep_counts and cell.get("execution_count") is not None:
                cell["execution_count"] = None
                stats["execution_counts_cleared"] += 1
            outputs = cell.get("outputs")
            if isinstance(outputs, list):
                if keep_outputs:
                    kept = []
                    for out in outputs:
                        if _is_widget_output(out) and not keep_widget_state:
                            stats["widget_states_removed"] += 1
                        else:
                            kept.append(out)
                    cell["outputs"] = kept
                else:
                    stats["outputs_removed"] += len(outputs)
                    stats["widget_states_removed"] += sum(
                        1 for out in outputs if _is_widget_output(out))
                    cell["outputs"] = []
        if not keep_metadata and isinstance(cell.get("metadata"), dict):
            stats["metadata_entries_removed"] += len(cell["metadata"])
            cell["metadata"] = {}

    return cleaned, stats


def dump_notebook(nb):
    """Serialise a notebook the way Jupyter does: indent 1, LF endings."""
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def process_file(path, *, keep_outputs=False, keep_counts=False,
                 keep_metadata=False, keep_widget_state=False,
                 in_place=False, output_dir=None):
    """Clean one notebook file. Returns a result dict (never raises
    for a bad file — the error is recorded in the result instead)."""
    result = {"path": str(path), "ok": False, "changed": False,
              "error": None, "stats": None,
              "bytes_before": 0, "bytes_after": 0, "bytes_saved": 0}
    try:
        raw = path.read_bytes()
    except OSError as exc:
        result["error"] = f"cannot read file: {exc.strerror or exc}"
        return result
    result["bytes_before"] = len(raw)
    try:
        nb = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        result["error"] = f"invalid JSON: {exc}"
        return result
    try:
        cleaned, stats = clean_notebook(
            nb, keep_outputs=keep_outputs, keep_counts=keep_counts,
            keep_metadata=keep_metadata,
            keep_widget_state=keep_widget_state)
    except NotebookError as exc:
        result["error"] = str(exc)
        return result

    text = dump_notebook(cleaned)
    result["bytes_after"] = len(text.encode("utf-8"))
    result["bytes_saved"] = result["bytes_before"] - result["bytes_after"]
    result["stats"] = stats
    # "Changed" means the cleaned notebook differs from the file on
    # disk. A notebook that is already clean serialises identically
    # only if it was already written with indent=1; comparing the
    # parsed structures is the honest check, and it is what --check
    # uses. For byte accounting we still report the serialised size.
    result["changed"] = cleaned != nb
    result["ok"] = True

    if result["changed"] and in_place:
        path.write_text(text, encoding="utf-8")
    elif result["changed"] and output_dir is not None:
        dest = Path(output_dir) / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        result["written_to"] = str(dest)
    return result


def collect_paths(targets, recursive=False):
    """Expand CLI targets into a sorted list of .ipynb files.

    A directory target needs --recursive; a bare file target is
    always accepted. Non-notebook files are ignored, never errored.
    """
    found = []
    for target in targets:
        path = Path(target)
        if not path.exists():
            raise NotebookError(f"no such file or directory: {target}")
        if path.is_file():
            if path.suffix == ".ipynb":
                found.append(path)
            else:
                raise NotebookError(
                    f"not a .ipynb file: {target} (refusing to guess)")
        elif recursive:
            found.extend(sorted(path.rglob("*.ipynb")))
        else:
            raise NotebookError(
                f"{target} is a directory — pass --recursive to scan it")
    # De-duplicate while keeping order (overlapping targets).
    seen, unique = set(), []
    for path in found:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def format_report(results, json_output=False):
    """Render the per-file results as text (or JSON with --json)."""
    if json_output:
        return json.dumps(results, indent=2)
    lines = []
    total_saved = 0
    for res in results:
        if not res["ok"]:
            lines.append(f"{res['path']}: ERROR — {res['error']}")
            continue
        stats = res["stats"]
        saved = res["bytes_saved"]
        total_saved += max(saved, 0)
        if not res["changed"]:
            lines.append(f"{res['path']}: already clean "
                         f"({res['bytes_before']} B, {stats['cells']} cells)")
            continue
        pct = (100.0 * saved / res["bytes_before"]
               if res["bytes_before"] else 0.0)
        lines.append(
            f"{res['path']}: {res['bytes_before']} -> "
            f"{res['bytes_after']} B ({saved} B saved, {pct:.1f}%), "
            f"{stats['outputs_removed']} outputs removed, "
            f"{stats['execution_counts_cleared']} execution counts cleared, "
            f"{stats['metadata_entries_removed']} metadata entries removed"
            + (f", {stats['widget_states_removed']} widget states removed"
               if stats["widget_states_removed"] else ""))
    dirty = sum(1 for r in results if r["ok"] and r["changed"])
    errors = sum(1 for r in results if not r["ok"])
    lines.append(f"{len(results)} notebook(s): {dirty} dirty, "
                 f"{len(results) - dirty - errors} clean, {errors} error(s); "
                 f"{total_saved} B total saved")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Strip outputs and execution metadata from Jupyter "
                    "notebooks so they commit cleanly to git.")
    parser.add_argument("paths", nargs="+",
                        help=".ipynb file(s) or director(ies) to clean")
    parser.add_argument("--in-place", action="store_true",
                        help="rewrite dirty notebooks in place")
    parser.add_argument("--check", action="store_true",
                        help="exit 1 if any notebook is dirty, write nothing")
    parser.add_argument("--output", metavar="DIR",
                        help="write cleaned copies into DIR, originals "
                             "untouched")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="scan directories recursively for .ipynb files")
    parser.add_argument("--keep-outputs", action="store_true",
                        help="keep cell outputs; only strip counts/metadata")
    parser.add_argument("--keep-counts", action="store_true",
                        help="keep execution counts")
    parser.add_argument("--keep-metadata", action="store_true",
                        help="keep cell and notebook metadata")
    parser.add_argument("--keep-widget-state", action="store_true",
                        help="keep Jupyter widget state")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    args = parser.parse_args(argv)

    if args.check and (args.in_place or args.output):
        parser.error("--check cannot be combined with --in-place/--output")
    if args.in_place and args.output:
        parser.error("--in-place cannot be combined with --output")

    try:
        files = collect_paths(args.paths, recursive=args.recursive)
    except NotebookError as exc:
        print(f"nb-clean: error: {exc}", file=sys.stderr)
        return 2
    if not files:
        print("nb-clean: no .ipynb files found", file=sys.stderr)
        return 2

    opts = dict(keep_outputs=args.keep_outputs,
                keep_counts=args.keep_counts,
                keep_metadata=args.keep_metadata,
                keep_widget_state=args.keep_widget_state,
                in_place=args.in_place,
                output_dir=args.output)
    results = [process_file(path, **opts) for path in files]
    print(format_report(results, json_output=args.json))

    if any(not r["ok"] for r in results):
        return 2
    if args.check and any(r["changed"] for r in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
