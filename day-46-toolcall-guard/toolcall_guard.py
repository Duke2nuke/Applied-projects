"""ToolCall Guard — a declarative pre-execution policy engine for LLM agent tool calls.

An agent that can *act* (run shell commands, write files, send email, issue
refunds) needs a gate between "the model decided to call a tool" and "the
tool actually runs". This module is that gate: it reads a JSON policy file
and a JSONL stream of *planned* tool calls, and returns one decision per
call — ALLOW, DENY or CONFIRM (needs a human) — with a machine-readable
reason code. It never runs the tool itself.

Rules are checked in a fixed order, so the first matching rule decides:

  1. unknown tool            -> DENY   (tool not listed in the policy)
  2. deny_arg_patterns       -> DENY   (regex match on an argument value)
  3. deny_if_missing         -> DENY   (a required argument is absent)
  4. require_arg_patterns    -> DENY   (argument does not match any allowed pattern)
  5. path_args               -> DENY   (a path argument escapes its allowed prefixes,
                                        or matches a forbidden name such as .env)
  6. max_amount              -> DENY   (a numeric argument exceeds its cap)
  7. max_calls (budget)      -> DENY   (tool called more than N times in this run)
  8. confirm / confirm_when  -> CONFIRM (human approval required)
  9. otherwise               -> ALLOW

Standard library only. No network, no API keys, no model.

Usage:
    python toolcall_guard.py policy.json calls.jsonl
    python toolcall_guard.py policy.json calls.jsonl --decisions out.jsonl
    python toolcall_guard.py policy.json calls.jsonl --audit audit.jsonl --json-summary
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import PurePosixPath

DECISION_ALLOW = "ALLOW"
DECISION_DENY = "DENY"
DECISION_CONFIRM = "CONFIRM"


@dataclass
class Decision:
    call_id: str
    tool: str
    decision: str
    reason: str
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "tool": self.tool,
            "decision": self.decision,
            "reason": self.reason,
            "detail": self.detail,
        }


class PolicyError(ValueError):
    """Raised when a policy file is malformed."""


def _compile_patterns(patterns, where: str) -> list:
    compiled = []
    for p in patterns:
        try:
            compiled.append(re.compile(p))
        except re.error as exc:
            raise PolicyError(f"invalid regex in {where}: {p!r} ({exc})")
    return compiled


@dataclass
class ToolPolicy:
    name: str
    deny_arg_patterns: dict = field(default_factory=dict)      # arg -> [compiled regex]
    require_arg_patterns: dict = field(default_factory=dict)   # arg -> [compiled regex]
    deny_if_missing: list = field(default_factory=list)        # arg names
    path_args: dict = field(default_factory=dict)              # arg -> {"allowed_prefixes": [...], "forbidden_names": [...]}
    max_amount: dict = field(default_factory=dict)             # arg -> max number
    max_calls: int | None = None
    confirm: bool = False
    confirm_when: dict = field(default_factory=dict)           # {"arg": str, "list_longer_than": int}

    @classmethod
    def from_dict(cls, name: str, raw: dict) -> "ToolPolicy":
        if not isinstance(raw, dict):
            raise PolicyError(f"policy for tool {name!r} must be an object")
        deny = {
            arg: _compile_patterns(pats, f"{name}.deny_arg_patterns.{arg}")
            for arg, pats in raw.get("deny_arg_patterns", {}).items()
        }
        require = {
            arg: _compile_patterns(pats, f"{name}.require_arg_patterns.{arg}")
            for arg, pats in raw.get("require_arg_patterns", {}).items()
        }
        max_calls = raw.get("max_calls")
        if max_calls is not None and (not isinstance(max_calls, int) or max_calls < 1):
            raise PolicyError(f"{name}.max_calls must be a positive integer")
        return cls(
            name=name,
            deny_arg_patterns=deny,
            require_arg_patterns=require,
            deny_if_missing=list(raw.get("deny_if_missing", [])),
            path_args=dict(raw.get("path_args", {})),
            max_amount=dict(raw.get("max_amount", {})),
            max_calls=max_calls,
            confirm=bool(raw.get("confirm", False)),
            confirm_when=dict(raw.get("confirm_when", {})),
        )


@dataclass
class Policy:
    tools: dict  # tool name -> ToolPolicy
    default_decision: str = DECISION_ALLOW

    @classmethod
    def from_dict(cls, raw: dict) -> "Policy":
        if not isinstance(raw, dict):
            raise PolicyError("policy file must contain a JSON object")
        tools_raw = raw.get("tools")
        if not isinstance(tools_raw, dict) or not tools_raw:
            raise PolicyError("policy file must define a non-empty 'tools' object")
        return cls(
            tools={name: ToolPolicy.from_dict(name, spec) for name, spec in tools_raw.items()},
            default_decision=raw.get("default_decision", DECISION_ALLOW),
        )

    @classmethod
    def load(cls, path: str) -> "Policy":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def _path_is_inside(path: str, prefix: str) -> bool:
    """True if POSIX path stays inside prefix after resolving '.' and '..'."""
    parts: list[str] = []
    for part in PurePosixPath(path).parts:
        if part in ("/", "."):
            continue
        if part == "..":
            if not parts:
                return False  # escapes the root of the given path
            parts.pop()
        else:
            parts.append(part)
    resolved = "/" + "/".join(parts)
    prefix_norm = prefix.rstrip("/") or "/"
    return resolved == prefix_norm or resolved.startswith(prefix_norm + "/")


def _check_path_arg(arg: str, value, spec: dict) -> str | None:
    """Return a denial detail string, or None if the path is fine."""
    if not isinstance(value, str):
        return f"path argument {arg!r} must be a string, got {type(value).__name__}"
    forbidden = spec.get("forbidden_names", [])
    name = PurePosixPath(value).name
    if name in forbidden:
        return f"path {value!r} is a forbidden name ({name!r})"
    prefixes = spec.get("allowed_prefixes", [])
    if prefixes and not any(_path_is_inside(value, p) for p in prefixes):
        return f"path {value!r} is outside allowed prefixes {prefixes}"
    return None


class Guard:
    """Evaluates planned tool calls against a policy, tracking per-run budgets."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.call_counts: dict[str, int] = {}

    def evaluate(self, call: dict) -> Decision:
        call_id = str(call.get("id", "?"))
        tool = call.get("tool", "")
        args = call.get("arguments", {})
        if not isinstance(args, dict):
            return Decision(call_id, tool, DECISION_DENY, "malformed_call",
                            "arguments must be an object")

        spec = self.policy.tools.get(tool)
        if spec is None:
            return Decision(call_id, tool, DECISION_DENY, "unknown_tool",
                            f"tool {tool!r} is not in the policy")

        # 2. Deny patterns on argument values.
        for arg, patterns in spec.deny_arg_patterns.items():
            value = args.get(arg)
            if isinstance(value, str):
                for pat in patterns:
                    if pat.search(value):
                        return Decision(call_id, tool, DECISION_DENY, "deny_pattern",
                                        f"argument {arg!r} matches forbidden pattern {pat.pattern!r}")

        # 3. Required arguments missing.
        for arg in spec.deny_if_missing:
            if arg not in args or args[arg] in (None, ""):
                return Decision(call_id, tool, DECISION_DENY, "missing_argument",
                                f"required argument {arg!r} is missing or empty")

        # 4. Argument must match an allowed pattern.
        for arg, patterns in spec.require_arg_patterns.items():
            value = args.get(arg)
            if not isinstance(value, str) or not any(p.search(value) for p in patterns):
                return Decision(call_id, tool, DECISION_DENY, "disallowed_value",
                                f"argument {arg!r} does not match any allowed pattern")

        # 5. Path confinement.
        for arg, path_spec in spec.path_args.items():
            if arg in args:
                detail = _check_path_arg(arg, args[arg], path_spec)
                if detail is not None:
                    return Decision(call_id, tool, DECISION_DENY, "path_outside_allowed",
                                    detail)

        # 6. Numeric caps.
        for arg, cap in spec.max_amount.items():
            value = args.get(arg)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > cap:
                return Decision(call_id, tool, DECISION_DENY, "amount_over_cap",
                                f"argument {arg!r} is {value}, cap is {cap}")

        # 7. Per-run budget.
        self.call_counts[tool] = self.call_counts.get(tool, 0) + 1
        if spec.max_calls is not None and self.call_counts[tool] > spec.max_calls:
            return Decision(call_id, tool, DECISION_DENY, "budget_exceeded",
                            f"{tool} called {self.call_counts[tool]} times, max {spec.max_calls} per run")

        # 8. Human confirmation.
        if spec.confirm:
            return Decision(call_id, tool, DECISION_CONFIRM, "requires_confirmation",
                            f"{tool} always requires human confirmation")
        cw = spec.confirm_when
        if cw:
            arg = cw.get("arg")
            limit = cw.get("list_longer_than")
            value = args.get(arg)
            if isinstance(value, list) and isinstance(limit, int) and len(value) > limit:
                return Decision(call_id, tool, DECISION_CONFIRM, "requires_confirmation",
                                f"argument {arg!r} has {len(value)} items, over the {limit} auto-approve limit")

        return Decision(call_id, tool, DECISION_ALLOW, "allowed", "")


def load_calls(path: str) -> list[dict]:
    calls = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                call = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}")
            if not isinstance(call, dict) or "tool" not in call:
                raise ValueError(f"{path}:{lineno}: each call must be an object with a 'tool'")
            calls.append(call)
    if not calls:
        raise ValueError(f"{path}: no tool calls found")
    return calls


def summarise(decisions: list[Decision]) -> dict:
    by_decision: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    by_tool: dict[str, dict[str, int]] = {}
    for d in decisions:
        by_decision[d.decision] = by_decision.get(d.decision, 0) + 1
        by_reason[d.reason] = by_reason.get(d.reason, 0) + 1
        by_tool.setdefault(d.tool, {}).setdefault(d.decision, 0)
        by_tool[d.tool][d.decision] += 1
    return {
        "total": len(decisions),
        "by_decision": by_decision,
        "by_reason": by_reason,
        "by_tool": by_tool,
        "denied": by_decision.get(DECISION_DENY, 0),
        "needs_confirmation": by_decision.get(DECISION_CONFIRM, 0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Decide ALLOW / DENY / CONFIRM for planned agent tool calls.")
    parser.add_argument("policy", help="JSON policy file")
    parser.add_argument("calls", help="JSONL file of planned tool calls")
    parser.add_argument("--decisions", help="write one decision JSON object per line here")
    parser.add_argument("--audit", help="append timestamped audit lines here")
    parser.add_argument("--json-summary", action="store_true",
                        help="print the summary as JSON instead of a table")
    args = parser.parse_args(argv)

    try:
        policy = Policy.load(args.policy)
        calls = load_calls(args.calls)
    except (OSError, ValueError, PolicyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    guard = Guard(policy)
    decisions = [guard.evaluate(call) for call in calls]
    summary = summarise(decisions)

    if args.decisions:
        with open(args.decisions, "w", encoding="utf-8") as fh:
            for d in decisions:
                fh.write(json.dumps(d.as_dict()) + "\n")

    if args.audit:
        now = datetime.now(timezone.utc).isoformat()
        with open(args.audit, "a", encoding="utf-8") as fh:
            for d in decisions:
                entry = d.as_dict()
                entry["audited_at_utc"] = now
                fh.write(json.dumps(entry) + "\n")

    if args.json_summary:
        print(json.dumps(summary, indent=2))
    else:
        print(f"ToolCall Guard: {summary['total']} planned calls")
        for d in decisions:
            mark = {"ALLOW": "  ok", "DENY": " DENY", "CONFIRM": "ASK ?"}[d.decision]
            line = f"[{mark}] {d.call_id} {d.tool} — {d.reason}"
            if d.detail:
                line += f" ({d.detail})"
            print(line)
        print(f"Summary: {summary['by_decision'].get('ALLOW', 0)} allow, "
              f"{summary['denied']} deny, {summary['needs_confirmation']} need confirmation")

    return 1 if summary["denied"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
