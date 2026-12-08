"""Tests for skill_lint.py — run with: python -m unittest test_skill_lint -v"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import skill_lint  # noqa: E402


def write_skill(root, name, content, extra_files=None):
    skill = Path(root) / name
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text(content, encoding="utf-8")
    for rel, text in (extra_files or {}).items():
        p = skill / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return skill


VALID = """\
---
name: csv-summariser
description: Summarise a CSV file into row counts and column stats. Use when you need a quick overview of a CSV before analysing it.
license: MIT
metadata:
  author: test
  version: '1.0'
---

# CSV Summariser

Count rows and describe columns.

See the [reference](references/format.md) and run [the script](scripts/summarise.py).
"""


class TestValidSkill(unittest.TestCase):
    def test_valid_skill_has_no_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "csv-summariser", VALID, {
                "references/format.md": "# format\n",
                "scripts/summarise.py": "print('ok')\n",
            })
            self.assertEqual(skill_lint.validate_skill(skill), [])


class TestNameRules(unittest.TestCase):
    def test_missing_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "no-name", "---\ndescription: Does a thing. Use when testing.\n---\n\nBody.\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("MISSING_NAME", codes)

    def test_uppercase_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "badname", "---\nname: BadName\ndescription: Does a thing. Use when testing.\n---\n\nBody.\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("BAD_NAME", codes)

    def test_consecutive_hyphens(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "bad--name", "---\nname: bad--name\ndescription: Does a thing. Use when testing.\n---\n\nBody.\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("BAD_NAME", codes)
            self.assertIn("BAD_DIRECTORY_NAME", codes)

    def test_name_directory_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "other-name", "---\nname: csv-summariser\ndescription: Does a thing. Use when testing.\n---\n\nBody.\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("NAME_DIRECTORY_MISMATCH", codes)

    def test_name_too_long(self):
        long_name = "a" * 65
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, long_name, f"---\nname: {long_name}\ndescription: Does a thing. Use when testing.\n---\n\nBody.\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("NAME_TOO_LONG", codes)


class TestDescriptionRules(unittest.TestCase):
    def test_missing_description(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "no-desc", "---\nname: no-desc\n---\n\nBody.\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("MISSING_DESCRIPTION", codes)

    def test_description_too_long(self):
        long_desc = "x" * 1025
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "long-desc", f"---\nname: long-desc\ndescription: {long_desc}\n---\n\nBody.\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("DESCRIPTION_TOO_LONG", codes)

    def test_description_without_when_is_warning_not_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "no-when", "---\nname: no-when\ndescription: Summarises CSV files into neat tables for quick inspection by analysts.\n---\n\nBody.\n")
            findings = skill_lint.validate_skill(skill)
            self.assertTrue(any(f.code == "DESCRIPTION_NO_WHEN" and f.severity == "warning" for f in findings))
            self.assertFalse(any(f.severity == "error" for f in findings))


class TestFrontmatterAndBody(unittest.TestCase):
    def test_missing_frontmatter(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "no-fm", "# Just a heading\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("NO_FRONTMATTER", codes)

    def test_unterminated_frontmatter(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "unterminated", "---\nname: unterminated\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("UNTERMINATED_FRONTMATTER", codes)

    def test_unknown_field_is_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "unknown-field", "---\nname: unknown-field\ndescription: Does a thing. Use when testing.\nflavour: vanilla\n---\n\nBody.\n")
            findings = skill_lint.validate_skill(skill)
            self.assertTrue(any(f.code == "UNKNOWN_FIELD" and f.severity == "warning" for f in findings))

    def test_empty_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "empty-body", "---\nname: empty-body\ndescription: Does a thing. Use when testing.\n---\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("EMPTY_BODY", codes)

    def test_body_over_500_lines_is_warning(self):
        body = "\n".join(f"Line {i}" for i in range(501))
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "long-body", f"---\nname: long-body\ndescription: Does a thing. Use when testing.\n---\n\n{body}\n")
            findings = skill_lint.validate_skill(skill)
            self.assertTrue(any(f.code == "BODY_TOO_LONG" and f.severity == "warning" for f in findings))

    def test_compatibility_too_long(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "long-compat", f"---\nname: long-compat\ndescription: Does a thing. Use when testing.\ncompatibility: {'x' * 501}\n---\n\nBody.\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("COMPATIBILITY_TOO_LONG", codes)


class TestReferences(unittest.TestCase):
    def test_missing_referenced_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "missing-ref", "---\nname: missing-ref\ndescription: Does a thing. Use when testing.\n---\n\nSee [the guide](references/guide.md).\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("MISSING_REFERENCE", codes)

    def test_absolute_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "abs-ref", "---\nname: abs-ref\ndescription: Does a thing. Use when testing.\n---\n\nSee [the guide](/etc/guide.md).\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("ABSOLUTE_REFERENCE", codes)

    def test_http_links_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = write_skill(tmp, "http-ref", "---\nname: http-ref\ndescription: Does a thing. Use when testing.\n---\n\nSee [the spec](https://agentskills.io/specification).\n")
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertNotIn("MISSING_REFERENCE", codes)


class TestMissingSkillMd(unittest.TestCase):
    def test_missing_skill_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            skill = Path(tmp) / "empty-skill"
            skill.mkdir()
            codes = [f.code for f in skill_lint.validate_skill(skill)]
            self.assertIn("MISSING_SKILL_MD", codes)


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(Path(__file__).parent / "skill_lint.py"), *args],
            capture_output=True, text=True)

    def test_cli_valid_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_skill(tmp, "csv-summariser", VALID, {
                "references/format.md": "# format\n",
                "scripts/summarise.py": "print('ok')\n",
            })
            result = self.run_cli(str(Path(tmp) / "csv-summariser"))
            self.assertEqual(result.returncode, 0)
            self.assertIn("VALID", result.stdout)

    def test_cli_broken_exits_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_skill(tmp, "broken", "---\nname: Broken\ndescription: x\n---\n\nBody.\n")
            result = self.run_cli(str(Path(tmp) / "broken"))
            self.assertEqual(result.returncode, 1)
            self.assertIn("INVALID", result.stdout)

    def test_cli_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_skill(tmp, "csv-summariser", VALID, {
                "references/format.md": "# format\n",
                "scripts/summarise.py": "print('ok')\n",
            })
            result = self.run_cli(str(Path(tmp) / "csv-summariser"), "--json")
            self.assertEqual(result.returncode, 0)
            report = json.loads(result.stdout)
            self.assertTrue(report["summary"]["valid"])
            self.assertEqual(report["summary"]["errors"], 0)

    def test_cli_missing_path_exits_two(self):
        result = self.run_cli("/nonexistent/path/xyz")
        self.assertEqual(result.returncode, 2)

    def test_cli_validates_a_directory_of_skills(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = VALID.replace("csv-summariser", "good-one")
            write_skill(tmp, "good-one", good, {
                "references/format.md": "# format\n",
                "scripts/summarise.py": "print('ok')\n",
            })
            write_skill(tmp, "bad-one", "---\nname: Bad\ndescription: x\n---\n\nBody.\n")
            result = self.run_cli(tmp)
            self.assertEqual(result.returncode, 1)
            self.assertIn("good-one: OK", result.stdout)
            self.assertIn("2 skill(s)", result.stdout)

    def test_cli_strict_turns_warning_into_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_skill(tmp, "no-when", "---\nname: no-when\ndescription: Summarises CSV files into neat tables for quick inspection by analysts.\n---\n\nBody.\n")
            self.assertEqual(self.run_cli(str(Path(tmp) / "no-when")).returncode, 0)
            self.assertEqual(self.run_cli(str(Path(tmp) / "no-when"), "--strict").returncode, 1)


if __name__ == "__main__":
    unittest.main()
