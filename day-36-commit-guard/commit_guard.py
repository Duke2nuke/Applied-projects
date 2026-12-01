#!/usr/bin/env python3
"""commit-guard: a zero-dependency Conventional Commits message linter.

Checks one commit message (from a file, ``--message``, stdin, or the last N
commits of a git repo) against the Conventional Commits spec plus the
house rules most open-source projects actually enforce in review:

- ``type[(scope)][!]: description`` subject, with a known type
- subject <= 72 chars, description lowercase, no trailing period,
  imperative mood ("fix", not "fixed")
- blank line between subject and body, body lines <= 72 chars
- ``BREAKING CHANGE:`` footers agree with the ``!`` marker
- issue footers (``Fixes #123``) are well formed

Exit code 0 = all messages pass, 1 = at least one fails, 2 = usage error.
``--strict`` turns warnings into errors. ``--fix`` prints a suggested
corrected subject for the fixable problems (lowercase type, trailing
period, capitalised description, past-tense first word).

Standard library only. No network, no git history is rewritten.
"""

import argparse
import json
import re
import subprocess
import sys

ALLOWED_TYPES = (
    "feat", "fix", "docs", "style", "refactor", "perf", "test",
    "build", "ci", "chore", "revert",
)

SUBJECT_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<desc>.+)$"
)
REVERT_RE = re.compile(r'^Revert "(?P<inner>.+)"$')
FOOTER_RE = re.compile(
    r"^(?P<key>[A-Za-z][A-Za-z0-9-]*)(?: #(?P<issue>\d+))?: (?P<value>.+)$"
)
ISSUE_REF_RE = re.compile(
    r"^(Fixes|Closes|Resolves|Refs?|See|Related to) #\d+(\s*,\s*#\d+)*$"
)
BREAKING_RE = re.compile(r"^BREAKING CHANGE: (?P<value>.+)$")

# First-word past-tense -> imperative, for the mood heuristic.
PAST_TO_IMPERATIVE = {
    "fixed": "fix", "added": "add", "changed": "change",
    "updated": "update", "removed": "remove", "improved": "improve",
    "created": "create", "implemented": "implement",
    "refactored": "refactor", "bumped": "bump", "deleted": "delete",
    "renamed": "rename", "moved": "move", "corrected": "correct",
    "introduced": "introduce", "replaced": "replace",
    "rewrote": "rewrite", "rewritten": "rewrite",
}

VAGUE_DESCRIPTIONS = {
    "stuff", "things", "misc", "various", "wip", "work in progress",
    "fix bug", "fixes", "update", "updates", "changes", "tweaks",
    "minor fix", "small fix", "bugfix", "bug fix",
}

# Words that may legitimately start a description with a capital letter.
PROPER_NOUN_STARTERS = {
    "API", "URL", "UI", "iOS", "macOS", "GitHub", "GitLab", "README",
    "JSON", "HTTP", "SQL", "CSS", "HTML", "OAuth", "JWT", "CI", "CD",
    "Docker", "Kubernetes", "Python", "JavaScript", "TypeScript",
}


class Issue:
    """One lint finding: code, severity (error/warning), text, suggestion."""

    def __init__(self, code, severity, message, suggestion=None):
        self.code = code
        self.severity = severity  # "error" or "warning"
        self.message = message
        self.suggestion = suggestion

    def to_dict(self):
        d = {"code": self.code, "severity": self.severity,
             "message": self.message}
        if self.suggestion:
            d["suggestion"] = self.suggestion
        return d

    def __str__(self):
        prefix = "ERROR" if self.severity == "error" else "WARN "
        text = f"[{self.code}] {prefix}: {self.message}"
        if self.suggestion:
            text += f" (suggestion: {self.suggestion})"
        return text


class LintResult:
    """The verdict for one commit message."""

    def __init__(self, message, issues, skipped=False):
        self.message = message
        self.issues = issues
        self.skipped = skipped

    @property
    def errors(self):
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self):
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def passed(self):
        return not self.errors

    def to_dict(self):
        return {
            "message": self.message,
            "passed": self.passed,
            "skipped": self.skipped,
            "issues": [i.to_dict() for i in self.issues],
        }


def _is_merge_subject(subject):
    return subject.startswith("Merge ") or subject.startswith("Merge branch")


def _check_subject(subject, issues, allowed_types=ALLOWED_TYPES):
    """Validate the subject line; return the parsed parts or None."""
    if not subject.strip():
        issues.append(Issue("E01", "error", "Subject line is empty."))
        return None
    if len(subject) > 72:
        issues.append(Issue(
            "E05", "error",
            f"Subject is {len(subject)} chars (max 72).",
            suggestion="Shorten the subject; move detail into the body."))
    elif len(subject) > 50:
        issues.append(Issue(
            "W01", "warning",
            f"Subject is {len(subject)} chars; 50 or fewer reads better "
            "in `git log --oneline`."))
    if re.search(r"\bWIP\b", subject, re.IGNORECASE):
        issues.append(Issue(
            "W09", "warning", "Subject contains WIP — squash or reword "
            "before merging."))

    revert = REVERT_RE.match(subject)
    if revert:
        inner = revert.group("inner")
        inner_issues = []
        _check_subject(inner, inner_issues, allowed_types)
        # A revert wraps a valid message; only its own format matters here.
        for issue in inner_issues:
            if issue.code in ("E02", "E03", "E04"):
                issues.append(Issue(
                    issue.code, "error",
                    f"Reverted message is not a valid Conventional Commit: "
                    f"{issue.message}"))
        return {"type": "revert", "desc": inner}

    match = SUBJECT_RE.match(subject)
    if not match:
        empty_desc = re.match(
            r"^[A-Za-z]+(?:\([^()]*\))?!?:\s*$", subject)
        if empty_desc:
            issues.append(Issue(
                "E04", "error", "Description after the colon is empty."))
        else:
            issues.append(Issue(
                "E02", "error",
                "Subject is not 'type[(scope)][!]: description'.",
                suggestion="e.g. 'fix(auth): reject expired tokens'"))
        return None

    type_ = match.group("type")
    scope = match.group("scope")
    breaking = bool(match.group("breaking"))
    desc = match.group("desc")

    if type_ != type_.lower():
        issues.append(Issue(
            "E03", "error", f"Type '{type_}' must be lowercase.",
            suggestion=f"Use '{type_.lower()}'."))
        type_ = type_.lower()
    if type_ not in allowed_types:
        issues.append(Issue(
            "E03", "error",
            f"Unknown type '{type_}'. Allowed: {', '.join(allowed_types)}.",
            suggestion="Use 'feat' for a new feature, 'fix' for a bug fix, "
                       "'chore' for maintenance."))
    if scope is not None and not scope.strip():
        issues.append(Issue(
            "E02", "error", "Empty scope '()' — drop the parentheses."))
    if not desc.strip():
        issues.append(Issue(
            "E04", "error", "Description after the colon is empty."))
        return {"type": type_, "scope": scope, "breaking": breaking,
                "desc": desc}
    if desc != desc.strip():
        issues.append(Issue(
            "E02", "error", "Description has leading/trailing whitespace."))
        desc = desc.strip()
    if desc.endswith("."):
        issues.append(Issue(
            "W03", "warning", "Description ends with a period.",
            suggestion=f"Use '{desc[:-1]}'."))
    first_word = desc.split()[0] if desc.split() else ""
    if first_word and first_word[0].isupper() \
            and first_word not in PROPER_NOUN_STARTERS \
            and not first_word.isupper():
        issues.append(Issue(
            "W02", "warning",
            f"Description starts with a capital '{first_word}'.",
            suggestion=f"Use '{first_word[0].lower()}{first_word[1:]}'."))
    lowered = first_word.lower()
    if lowered in PAST_TO_IMPERATIVE:
        issues.append(Issue(
            "W04", "warning",
            f"Description uses past tense '{first_word}' — commit messages "
            "describe what the commit does, in the imperative.",
            suggestion=f"Use '{PAST_TO_IMPERATIVE[lowered]}' instead."))
    if desc.lower().strip().rstrip(".") in VAGUE_DESCRIPTIONS:
        issues.append(Issue(
            "W05", "warning",
            f"Description '{desc}' is vague — say what changed.",
            suggestion="e.g. 'fix(auth): reject expired tokens on login'"))
    return {"type": type_, "scope": scope, "breaking": breaking,
            "desc": desc}


def _check_body_and_footer(lines, parsed, issues):
    """Validate everything after the subject line."""
    if len(lines) < 2:
        if parsed and parsed.get("breaking"):
            issues.append(Issue(
                "W07", "warning",
                "Subject marks a breaking change ('!') but there is no "
                "BREAKING CHANGE footer explaining it.",
                suggestion="Add a 'BREAKING CHANGE: ...' footer."))
        return
    if lines[1].strip() != "":
        issues.append(Issue(
            "E06", "error",
            "Missing blank line between subject and body.",
            suggestion="Put an empty line after the subject."))
    body_lines = lines[2:] if lines[1].strip() == "" else lines[1:]
    for idx, line in enumerate(body_lines, start=3):
        if len(line) > 72:
            issues.append(Issue(
                "W06", "warning",
                f"Body line {idx} is {len(line)} chars (max 72).",
                suggestion="Wrap the body at 72 columns."))
    # Footer block: trailing paragraph where at least one line looks like
    # a footer. A line there that matches no footer pattern is malformed.
    paragraphs = "\n".join(body_lines).split("\n\n")
    last_para = paragraphs[-1].strip().splitlines() if paragraphs else []
    footer_like = [ln for ln in last_para
                   if FOOTER_RE.match(ln) or ISSUE_REF_RE.match(ln)
                   or BREAKING_RE.match(ln)]
    attempted_footer = [ln for ln in last_para
                        if re.match(
                            r"^(Fixes|Closes|Resolves|Refs?|See)\b", ln)
                        or re.match(r"^[A-Za-z][A-Za-z0-9-]+ #?\d+$", ln)]
    if footer_like and len(footer_like) != len(last_para):
        for ln in last_para:
            if not (FOOTER_RE.match(ln) or ISSUE_REF_RE.match(ln)
                    or BREAKING_RE.match(ln)):
                issues.append(Issue(
                    "W08", "warning",
                    f"Footer line looks malformed: '{ln}'.",
                    suggestion="Use 'Key: value' or 'Fixes #123'."))
    elif not footer_like and attempted_footer:
        for ln in attempted_footer:
            issues.append(Issue(
                "W08", "warning",
                f"Footer line looks malformed: '{ln}'.",
                suggestion="Use 'Key: value' or 'Fixes #123'."))
    has_breaking_footer = any(BREAKING_RE.match(ln) for ln in last_para)
    if parsed and not parsed.get("merge"):
        if has_breaking_footer and not parsed.get("breaking"):
            issues.append(Issue(
                "W07", "warning",
                "Body has a BREAKING CHANGE footer but the subject has no "
                "'!' marker.",
                suggestion=f"Use '{parsed.get('type') or 'feat'}!: ...'"))
        if parsed.get("breaking") and not has_breaking_footer:
            issues.append(Issue(
                "W07", "warning",
                "Subject marks a breaking change ('!') but there is no "
                "BREAKING CHANGE footer explaining it.",
                suggestion="Add a 'BREAKING CHANGE: ...' footer."))


def lint_message(text, skip_merges=True, allowed_types=ALLOWED_TYPES):
    """Lint one commit message; return a LintResult."""
    message = text.strip("\n")
    if not message.strip():
        return LintResult(message, [Issue(
            "E01", "error", "Commit message is empty.")])
    lines = message.splitlines()
    subject = lines[0]
    if _is_merge_subject(subject):
        if skip_merges:
            return LintResult(message, [], skipped=True)
        issues = [Issue(
            "E02", "error",
            "Merge commit subject is not a Conventional Commits message.")]
        _check_body_and_footer(lines, None, issues)
        return LintResult(message, issues)
    issues = []
    parsed = _check_subject(subject, issues, allowed_types)
    _check_body_and_footer(lines, parsed, issues)
    return LintResult(message, issues)


def suggest_fix(text, allowed_types=ALLOWED_TYPES):
    """Return a best-effort corrected message, or None if unfixable.

    Fixes: type case, trailing period, capitalised description, past-tense
    first word, and a body glued to the subject (inserts the blank line).
    Returns None when the subject has no recognisable type or the type
    is unknown — guessing a type would be worse than no suggestion.
    """
    message = text.strip("\n")
    if not message.strip():
        return None
    subject = message.splitlines()[0]
    if _is_merge_subject(subject):
        return None
    match = SUBJECT_RE.match(subject)
    if not match:
        # Try to salvage "Type: desc" with a capitalised/unknown type.
        salvage = re.match(r"^([A-Za-z]+):\s+(.+)$", subject)
        if salvage and salvage.group(1).lower() in allowed_types:
            subject = (f"{salvage.group(1).lower()}: "
                       f"{salvage.group(2)}")
            match = SUBJECT_RE.match(subject)
        if not match:
            return None
    type_ = match.group("type").lower()
    if type_ not in allowed_types:
        return None
    scope = match.group("scope")
    breaking = "!" if match.group("breaking") else ""
    desc = match.group("desc").strip().rstrip(".")
    words = desc.split()
    if words:
        first = words[0]
        lowered = first.lower()
        if lowered in PAST_TO_IMPERATIVE:
            words[0] = PAST_TO_IMPERATIVE[lowered]
        elif first[0].isupper() and first not in PROPER_NOUN_STARTERS \
                and not first.isupper():
            words[0] = first[0].lower() + first[1:]
        desc = " ".join(words)
    fixed_subject = f"{type_}"
    if scope:
        fixed_subject += f"({scope.strip()})"
    fixed_subject += f"{breaking}: {desc}"
    rest = message.splitlines()[1:]
    if rest and rest[0].strip() != "":
        rest = [""] + rest  # blank line between subject and body
    return "\n".join([fixed_subject] + rest) if rest else fixed_subject


def read_git_messages(repo, count):
    """Return the last `count` commit subjects+bodies from a git repo."""
    cmd = ["git", "-C", repo, "log", f"-n{count}",
           "--format=%B%x1e"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"git log failed in {repo}: {proc.stderr.strip()}")
    raw = proc.stdout
    messages = [m for m in raw.split("\x1e") if m.strip()]
    return messages


def format_text(results, show_fix=False, allowed_types=ALLOWED_TYPES):
    out = []
    for result in results:
        subject = result.message.splitlines()[0] if result.message else ""
        if result.skipped:
            out.append(f"SKIP: {subject} (merge commit)")
            continue
        status = "PASS" if result.passed else "FAIL"
        out.append(f"{status}: {subject}")
        for issue in result.issues:
            out.append(f"  {issue}")
        if show_fix and not result.passed:
            fixed = suggest_fix(result.message, allowed_types)
            if fixed:
                out.append(f"  fixed: {fixed.splitlines()[0]}")
    n_fail = sum(1 for r in results if not r.passed and not r.skipped)
    n_skip = sum(1 for r in results if r.skipped)
    out.append(f"\n{len(results) - n_fail - n_skip} passed, "
               f"{n_fail} failed, {n_skip} skipped "
               f"({len(results)} checked)")
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="commit-guard",
        description="Lint commit messages against Conventional Commits.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("file", nargs="?", help="file holding one message")
    group.add_argument("--message", "-m", help="message text to lint")
    group.add_argument("--stdin", action="store_true",
                       help="read one message from stdin")
    group.add_argument("--range", "-n", type=int, metavar="N",
                       help="lint the last N commits of a git repo")
    parser.add_argument("--repo", default=".",
                        help="repo path for --range (default: .)")
    parser.add_argument("--include-merges", action="store_true",
                        help="also lint merge commits (skipped by default)")
    parser.add_argument("--strict", action="store_true",
                        help="warnings count as failures")
    parser.add_argument("--json", action="store_true",
                        help="print results as JSON")
    parser.add_argument("--fix", action="store_true",
                        help="print a suggested corrected message")
    parser.add_argument("--in-place", action="store_true",
                        help="with --fix and a file input, rewrite the file "
                             "with the suggested message")
    parser.add_argument("--allow-type", action="append", default=[],
                        metavar="TYPE",
                        help="also accept this commit type (repeatable)")
    parser.add_argument("--types", action="store_true",
                        help="list allowed types and exit")
    args = parser.parse_args(argv)

    allowed_types = tuple(ALLOWED_TYPES) + tuple(
        t.lower() for t in args.allow_type)

    if args.in_place and not (args.fix and args.file):
        parser.error("--in-place needs --fix and a file argument")

    if args.types:
        print("Allowed types: " + ", ".join(allowed_types))
        return 0

    try:
        if args.range is not None:
            if args.range < 1:
                parser.error("--range needs N >= 1")
            texts = read_git_messages(args.repo, args.range)
            results = [lint_message(t, skip_merges=not args.include_merges,
                                    allowed_types=allowed_types)
                       for t in texts]
        elif args.message is not None:
            results = [lint_message(args.message,
                                    skip_merges=not args.include_merges,
                                    allowed_types=allowed_types)]
        elif args.stdin:
            results = [lint_message(sys.stdin.read(),
                                    skip_merges=not args.include_merges,
                                    allowed_types=allowed_types)]
        elif args.file:
            with open(args.file, encoding="utf-8") as fh:
                results = [lint_message(fh.read(),
                                        skip_merges=not args.include_merges,
                                        allowed_types=allowed_types)]
        else:
            parser.error("give a file, --message, --stdin or --range")
    except FileNotFoundError as exc:
        print(f"commit-guard: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"commit-guard: {exc}", file=sys.stderr)
        return 2

    if args.in_place:
        # Single file input only: rewrite it with the suggested message,
        # then exit 0 (the message is now fixed) or 1 (unfixable).
        result = results[0]
        if result.passed:
            print(f"no change needed for {args.file}")
            return 0
        fixed = suggest_fix(result.message, allowed_types)
        if fixed and fixed != result.message.strip("\n"):
            with open(args.file, "w", encoding="utf-8") as fh:
                fh.write(fixed + "\n")
            print(f"rewrote {args.file}: {fixed.splitlines()[0]}")
            return 0
        print(f"no automatic fix for {args.file}", file=sys.stderr)
        return 1

    if args.strict:
        for r in results:
            if r.warnings and not r.errors:
                for w in r.warnings:
                    w.severity = "error"

    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
    else:
        print(format_text(results, show_fix=args.fix,
                          allowed_types=allowed_types))

    failed = sum(1 for r in results if not r.passed and not r.skipped)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
