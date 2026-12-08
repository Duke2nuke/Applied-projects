#!/usr/bin/env python3
"""skill-lint: validate Agent Skills directories against the agentskills.io spec.

An Agent Skill is a directory containing a SKILL.md file: YAML frontmatter
(name + description, plus optional fields) followed by Markdown instructions.
This tool checks a skill — or a whole directory of skills — against the
published spec (https://agentskills.io/specification) and reports errors
and warnings with file:line locations, in text or JSON, with CI-friendly
exit codes.

Standard library only. The frontmatter parser is deliberately minimal: it
supports scalar values (plain or single/double quoted) and one level of
nested mapping (used by `metadata:`). Multi-line block scalars are not
supported and are reported as an error — if you need those, use a full
YAML parser; this linter is for the common shape of SKILL.md files.

Usage:
    python skill_lint.py <skill-dir>            # validate one skill
    python skill_lint.py <skills-root>          # validate every child dir with a SKILL.md
    python skill_lint.py <skill-dir> --json     # machine-readable report
    python skill_lint.py <skill-dir> --strict   # warnings also fail (exit 1)

Exit codes: 0 = valid (no errors), 1 = validation errors found,
2 = usage error (missing path, unreadable file).
"""

import argparse
import json
import re
import sys
from pathlib import Path

# --- Spec constants (agentskills.io/specification) ---------------------------
MAX_NAME_LEN = 64
MAX_DESCRIPTION_LEN = 1024
MAX_COMPATIBILITY_LEN = 500
MAX_BODY_LINES = 500  # recommendation, not a hard limit -> warning
NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
KNOWN_FIELDS = {"name", "description", "license", "compatibility",
                "metadata", "allowed-tools"}
# A local file reference inside the body: [text](path) or `path` in a code
# fence is too noisy to check; only Markdown links/images are checked.
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")

# Common trigger words the spec asks descriptions to carry ("what + when").
WHEN_HINTS = ("when", "use when", "use this", "if you", "whenever")


class Finding:
    """One error or warning, with an optional file:line location."""

    def __init__(self, code, message, severity, path=None, line=None):
        self.code = code
        self.message = message
        self.severity = severity  # "error" | "warning"
        self.path = path
        self.line = line

    def to_dict(self):
        d = {"code": self.code, "severity": self.severity,
             "message": self.message}
        if self.path is not None:
            d["path"] = self.path
        if self.line is not None:
            d["line"] = self.line
        return d

    def __str__(self):
        loc = ""
        if self.path:
            loc = self.path + (f":{self.line}" if self.line else "") + ": "
        return f"{loc}{self.severity.upper()} [{self.code}] {self.message}"


def parse_frontmatter(text, rel_path):
    """Parse the leading --- ... --- block.

    Returns (fields, body, findings). fields maps key -> (value, line_no);
    values are str, or dict for a one-level nested mapping (metadata).
    """
    findings = []
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        findings.append(Finding(
            "NO_FRONTMATTER",
            "SKILL.md must start with a YAML frontmatter block delimited "
            "by '---' on its own line.", "error", rel_path, 1))
        return {}, text, findings

    closing = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            closing = i
            break
    if closing is None:
        findings.append(Finding(
            "UNTERMINATED_FRONTMATTER",
            "Frontmatter block never closed with a second '---'.",
            "error", rel_path, 1))
        return {}, text, findings

    fields = {}
    current_key = None
    for idx in range(1, closing):
        raw = lines[idx]
        line_no = idx + 1
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        stripped = raw.strip()
        if indent == 0 and ":" in stripped:
            key, _, value = stripped.partition(":")
            key = key.strip()
            value = value.strip()
            if key in fields:
                findings.append(Finding(
                    "DUPLICATE_FIELD", f"Frontmatter field '{key}' is "
                    "defined more than once.", "error", rel_path, line_no))
            if value in ("|", ">", "|-", ">-"):
                findings.append(Finding(
                    "UNSUPPORTED_MULTILINE",
                    f"Field '{key}' uses a block scalar; this linter only "
                    "supports single-line values.", "error", rel_path,
                    line_no))
                fields[key] = ("", line_no)
                current_key = None
                continue
            if value == "":
                fields[key] = ({}, line_no)  # nested mapping follows
            else:
                fields[key] = (_unquote(value), line_no)
            current_key = key if value == "" else None
        elif indent >= 2 and current_key is not None and ":" in stripped:
            parent, parent_line = fields[current_key]
            subkey, _, subvalue = stripped.partition(":")
            parent[subkey.strip()] = _unquote(subvalue.strip())
        else:
            findings.append(Finding(
                "MALFORMED_FRONTMATTER_LINE",
                f"Could not parse frontmatter line: {stripped!r}",
                "error", rel_path, line_no))
            current_key = None

    body = "\n".join(lines[closing + 1:])
    return fields, body, findings


def _unquote(value):
    """Strip one pair of matching single or double quotes."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _field(fields, name):
    """Return (value, line_no) or (None, None)."""
    entry = fields.get(name)
    if entry is None:
        return None, None
    return entry


def validate_skill(skill_dir):
    """Validate one skill directory. Returns a list of Findings."""
    skill_dir = Path(skill_dir)
    findings = []
    name = skill_dir.name
    skill_file = skill_dir / "SKILL.md"
    rel = f"{name}/SKILL.md"

    # --- directory name ------------------------------------------------------
    if not NAME_RE.match(name) or len(name) > MAX_NAME_LEN:
        findings.append(Finding(
            "BAD_DIRECTORY_NAME",
            f"Directory name {name!r} is not a valid skill name: use "
            "1-64 lowercase letters, digits and hyphens, no leading, "
            "trailing or consecutive hyphens.", "error", name))

    if not skill_file.is_file():
        findings.append(Finding(
            "MISSING_SKILL_MD",
            f"Skill directory {name!r} has no SKILL.md file.",
            "error", name))
        return findings

    try:
        text = skill_file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        findings.append(Finding(
            "NOT_UTF8", "SKILL.md is not valid UTF-8.", "error", rel))
        return findings

    fields, body, fm_findings = parse_frontmatter(text, rel)
    findings.extend(fm_findings)

    # --- unknown fields -------------------------------------------------------
    for key, (_, line_no) in fields.items():
        if key not in KNOWN_FIELDS:
            findings.append(Finding(
                "UNKNOWN_FIELD",
                f"Frontmatter field '{key}' is not in the spec; it will "
                "be ignored by agents.", "warning", rel, line_no))

    # --- name -----------------------------------------------------------------
    value, line_no = _field(fields, "name")
    if value is None:
        findings.append(Finding(
            "MISSING_NAME", "Frontmatter is missing the required 'name' "
            "field.", "error", rel))
    elif not isinstance(value, str):
        findings.append(Finding(
            "NAME_NOT_STRING", "'name' must be a string.", "error", rel,
            line_no))
    else:
        if len(value) > MAX_NAME_LEN:
            findings.append(Finding(
                "NAME_TOO_LONG",
                f"'name' is {len(value)} characters; the spec allows at "
                f"most {MAX_NAME_LEN}.", "error", rel, line_no))
        if not NAME_RE.match(value):
            findings.append(Finding(
                "BAD_NAME",
                f"'name' {value!r} must be lowercase letters, digits and "
                "hyphens only, with no leading, trailing or consecutive "
                "hyphens.", "error", rel, line_no))
        if value != name:
            findings.append(Finding(
                "NAME_DIRECTORY_MISMATCH",
                f"'name' {value!r} must match the parent directory name "
                f"{name!r}.", "error", rel, line_no))

    # --- description ----------------------------------------------------------
    value, line_no = _field(fields, "description")
    if value is None:
        findings.append(Finding(
            "MISSING_DESCRIPTION",
            "Frontmatter is missing the required 'description' field.",
            "error", rel))
    elif not isinstance(value, str):
        findings.append(Finding(
            "DESCRIPTION_NOT_STRING", "'description' must be a string.",
            "error", rel, line_no))
    else:
        if not value.strip():
            findings.append(Finding(
                "EMPTY_DESCRIPTION", "'description' must be non-empty.",
                "error", rel, line_no))
        elif len(value) > MAX_DESCRIPTION_LEN:
            findings.append(Finding(
                "DESCRIPTION_TOO_LONG",
                f"'description' is {len(value)} characters; the spec "
                f"allows at most {MAX_DESCRIPTION_LEN}.", "error", rel,
                line_no))
        else:
            lowered = value.lower()
            if len(value) < 40:
                findings.append(Finding(
                    "DESCRIPTION_TOO_SHORT",
                    "'description' is very short; the spec asks it to say "
                    "what the skill does and when to use it.",
                    "warning", rel, line_no))
            elif not any(h in lowered for h in WHEN_HINTS):
                findings.append(Finding(
                    "DESCRIPTION_NO_WHEN",
                    "'description' does not say when to use the skill "
                    "(e.g. 'Use when ...').", "warning", rel, line_no))

    # --- compatibility --------------------------------------------------------
    value, line_no = _field(fields, "compatibility")
    if value is not None:
        if not isinstance(value, str):
            findings.append(Finding(
                "COMPATIBILITY_NOT_STRING",
                "'compatibility' must be a string.", "error", rel, line_no))
        elif len(value) > MAX_COMPATIBILITY_LEN:
            findings.append(Finding(
                "COMPATIBILITY_TOO_LONG",
                f"'compatibility' is {len(value)} characters; the spec "
                f"allows at most {MAX_COMPATIBILITY_LEN}.", "error", rel,
                line_no))

    # --- metadata ---------------------------------------------------------------
    value, line_no = _field(fields, "metadata")
    if value is not None:
        if not isinstance(value, dict):
            findings.append(Finding(
                "METADATA_NOT_MAP",
                "'metadata' must be a mapping of string keys to string "
                "values.", "error", rel, line_no))
        else:
            for k, v in value.items():
                if not isinstance(v, str):
                    findings.append(Finding(
                        "METADATA_VALUE_NOT_STRING",
                        f"'metadata.{k}' must be a string, not "
                        f"{type(v).__name__}.", "error", rel, line_no))

    # --- allowed-tools ------------------------------------------------------------
    value, line_no = _field(fields, "allowed-tools")
    if value is not None and not isinstance(value, str):
        findings.append(Finding(
            "ALLOWED_TOOLS_NOT_STRING",
            "'allowed-tools' must be a space-separated string.",
            "error", rel, line_no))

    # --- body ---------------------------------------------------------------------
    body_lines = body.splitlines()
    if not body.strip():
        findings.append(Finding(
            "EMPTY_BODY",
            "SKILL.md has no Markdown body after the frontmatter; the "
            "body is what the agent reads when the skill activates.",
            "error", rel))
    elif len(body_lines) > MAX_BODY_LINES:
        findings.append(Finding(
            "BODY_TOO_LONG",
            f"SKILL.md body is {len(body_lines)} lines; the spec "
            f"recommends keeping it under {MAX_BODY_LINES} lines and "
            "moving detail into references/.", "warning", rel))

    # --- referenced files -----------------------------------------------------------
    for match in LINK_RE.finditer(body):
        target = match.group(1)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        if target.startswith("/"):
            findings.append(Finding(
                "ABSOLUTE_REFERENCE",
                f"Body links to absolute path {target!r}; references must "
                "be relative to the skill root.", "error", rel))
            continue
        target_path = skill_dir / target.split("#")[0]
        if not target_path.exists():
            findings.append(Finding(
                "MISSING_REFERENCE",
                f"Body references {target!r} but that file does not exist "
                "in the skill directory.", "error", rel))

    return findings


def find_skills(root):
    """Return skill directories under root: root itself if it has a
    SKILL.md, else each child directory that has one."""
    root = Path(root)
    if (root / "SKILL.md").is_file():
        return [root]
    return sorted(d for d in root.iterdir()
                  if d.is_dir() and (d / "SKILL.md").is_file())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate Agent Skills (SKILL.md) against the "
                    "agentskills.io spec.")
    parser.add_argument("path", help="skill directory, or a directory "
                        "containing skill directories")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    parser.add_argument("--strict", action="store_true",
                        help="warnings also fail (exit 1)")
    args = parser.parse_args(argv)

    root = Path(args.path)
    if not root.exists():
        print(f"error: no such path: {args.path}", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"error: not a directory: {args.path}", file=sys.stderr)
        return 2

    skills = find_skills(root)
    if not skills:
        print(f"error: no SKILL.md found in {args.path} or its immediate "
              "subdirectories", file=sys.stderr)
        return 2

    report = {}
    total_errors = total_warnings = 0
    for skill in skills:
        findings = validate_skill(skill)
        report[skill.name] = [f.to_dict() for f in findings]
        total_errors += sum(1 for f in findings if f.severity == "error")
        total_warnings += sum(1 for f in findings
                              if f.severity == "warning")

    failed = total_errors > 0 or (args.strict and total_warnings > 0)

    if args.json:
        print(json.dumps({
            "skills": report,
            "summary": {"skills": len(skills), "errors": total_errors,
                        "warnings": total_warnings,
                        "valid": not failed},
        }, indent=2))
    else:
        for skill in skills:
            display = []
            for f in report[skill.name]:
                display.append(Finding(f["code"], f["message"],
                                       f["severity"], f.get("path"),
                                       f.get("line")))
            if display:
                print(f"{skill.name}:")
                for f in display:
                    print(f"  {f}")
            else:
                print(f"{skill.name}: OK")
        print(f"\n{len(skills)} skill(s), {total_errors} error(s), "
              f"{total_warnings} warning(s) — "
              f"{'INVALID' if failed else 'VALID'}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
