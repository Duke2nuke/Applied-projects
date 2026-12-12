# Day 46 — ToolCall Guard: Pre-Execution Policy Engine for Agent Tool Calls (Day A: trending-skill)

A stdlib-only Python library + CLI that sits **between an LLM agent's
decision to call a tool and the tool actually running** — and returns one
verdict per planned call: **ALLOW, DENY, or CONFIRM** (needs a human).
It never executes the tool itself. You write the rules once as a JSON
policy; the guard enforces them deterministically on every call.

## The trend this builds with

**Agent-level guardrails — stopping a bad tool call *before* it runs.**
Tracing tells you what an agent did after the damage is done; the
December 2026 tooling round-ups all make the same point: the useful
layer is the one that refuses the call in the agent's own process.

- **Amiril, "The best LLM observability tools for AI agents,
  December 2026"** (updated 3 Dec 2026): ranks tools by whether they
  can *stop* anything, and at which layer — "Amiril ranks first because
  it stops a bad tool call before it runs… it checks each tool call
  against your rules inside the agent's own process, before the tool
  runs." Most tracing platforms only alert after the fact.
  https://amiril.ai/blog/best-llm-observability-tools
- **SteerPlane, "Best AI Agent Guardrails Tools 2026: 12 Compared"**
  (Dec 2026): sorts tools by where they run — "Agent-level tools see
  the agent's tool calls and can stop a single run… For limits on each
  agent run and checks on its tool calls, use an agent-level tool such
  as SteerPlane, Microsoft's Agent Governance Toolkit or your
  framework's own middleware." Gateways cap spend across keys; content
  guardrails check text; tracing only shows what happened.
  https://www.steerplane.com/guides/best-ai-agent-guardrails-tools
- **dyronrh/awesome-agentops-landscape** (updated 10 Dec 2026): the
  AgentOps convergence of DevOps + MLOps + LLMOps — tracing on
  OpenTelemetry `gen_ai.*` conventions, plus guardrails and governance
  as a core capability ("predefined safety constraints, fallback paths,
  and escalation rules that limit unsafe tool usage").
  https://github.com/dyronrh/awesome-agentops-landscape

This is the next slice after Day 45's trace summarizer (which reports
what happened) and Day 31's guardrail-lab (which red-teams a chatbot
and measures how much a guardrail pipeline stops). Day 46 is the
enforcement middleware itself: a reusable policy engine with
declarative rules, per-run budgets, and an audit log — the piece you
would actually wire into an agent loop or a CI gate.

## What it does

    python toolcall_guard.py policy.json examples/planned-calls.jsonl
    python toolcall_guard.py policy.json examples/planned-calls.jsonl --decisions examples/decisions.jsonl --audit examples/audit.jsonl
    python toolcall_guard.py policy.json calls.jsonl --json-summary

Rules are checked in a fixed order, so the first matching rule decides:

| # | Rule | Verdict |
|---|---|---|
| 1 | Tool not listed in the policy | DENY (`unknown_tool`) |
| 2 | Argument matches a forbidden regex (`rm -rf`, `sudo`, `curl … \| sh`) | DENY (`deny_pattern`) |
| 3 | A required argument is missing or empty | DENY (`missing_argument`) |
| 4 | Argument doesn't match any allowed pattern (`ORD-1234`, `https://…`) | DENY (`disallowed_value`) |
| 5 | Path argument escapes its allowed prefixes, or is a forbidden name (`.env`, `.pem`, `id_rsa`) — `..` traversal resolved, and `/workspace-evil` does not count as inside `/workspace` | DENY (`path_outside_allowed`) |
| 6 | Numeric argument over its cap (refund > Rs 5,000) | DENY (`amount_over_cap`) |
| 7 | Tool called more than its per-run budget | DENY (`budget_exceeded`) |
| 8 | Tool flagged `confirm`, or a list argument over the auto-approve limit (email to >3 people) | CONFIRM (`requires_confirmation`) |
| 9 | Nothing matched | ALLOW |

Exit codes: **0** = no denials, **1** = at least one denial (CI gate),
**2** = bad input or bad policy. `--decisions` writes one JSON verdict
per line; `--audit` appends timestamped audit lines.

## Example run (actually run, 11 Dec 2026)

`policy.json` is the example policy for a small support agent; the 16
planned calls in `examples/planned-calls.jsonl` are synthetic.

```
ToolCall Guard: 16 planned calls
[  ok] c01 shell.exec — allowed
[ DENY] c02 shell.exec — deny_pattern (argument 'command' matches forbidden pattern 'rm\s+...')
[ DENY] c03 shell.exec — deny_pattern (argument 'command' matches forbidden pattern 'curl\b.*\|\s*(sh|bash)')
[  ok] c04 file.write — allowed
[ DENY] c05 file.write — path_outside_allowed (path '/workspace/../etc/passwd' is outside allowed prefixes ['/workspace'])
[ DENY] c06 file.write — path_outside_allowed (path '/home/user/.env' is a forbidden name ('.env'))
[ DENY] c07 file.read — path_outside_allowed (path '/workspace/.env' is a forbidden name ('.env'))
[  ok] c08 email.send — allowed
[ASK ?] c09 email.send — requires_confirmation (argument 'to' has 5 items, over the 3 auto-approve limit)
[ASK ?] c10 refund.issue — requires_confirmation (refund.issue always requires human confirmation)
[ DENY] c11 refund.issue — amount_over_cap (argument 'amount' is 7500, cap is 5000)
[ DENY] c12 refund.issue — disallowed_value (argument 'order_id' does not match any allowed pattern)
[ DENY] c13 database.drop — unknown_tool (tool 'database.drop' is not in the policy)
[ DENY] c14 web.fetch — disallowed_value (argument 'url' does not match any allowed pattern)
[  ok] c15 web.fetch — allowed
[ DENY] c16 shell.exec — missing_argument (required argument 'command' is missing or empty)
Summary: 4 allow, 10 deny, 2 need confirmation
```

Note the ordering matters and is tested: the Rs 7,500 refund is denied
by the cap (rule 6) *before* the confirm flag (rule 8) can apply, so a
too-large refund is never merely "ask a human".

## Tests

    python -m unittest test_toolcall_guard -v

**29/29 tests pass** (stdlib `unittest`, ~0.01 s). Coverage: path
confinement edge cases (traversal, sibling-prefix trick), every rule
in the decision order, per-run budgets, confirm thresholds, malformed
policy/calls, CLI exit codes, and the shipped example end to end
(its 16 decisions are asserted exactly).

## 2-minute interview explainer

**Problem:** an LLM agent that can act — run shell commands, write
files, send email, issue refunds — is one bad tool call away from
deleting data, leaking a secret, or refunding Rs 7,500 it should not.
Tracing and evals only tell you after the fact.

**Approach:** a declarative policy file (JSON) lists the tools the
agent may use and, per tool, the rules: forbidden argument regexes,
required arguments, allowed-value patterns, path confinement with
`..` resolution, numeric caps, per-run call budgets, and
confirm-or-deny flags. A `Guard` evaluates each planned call against
the rules in a fixed order and returns ALLOW / DENY / CONFIRM with a
reason code. It is stdlib-only, so it drops into any agent loop or
CI gate with no dependencies.

**Results:** on the 16-call synthetic example, 4 allowed, 10 denied,
2 sent for human confirmation — including `rm -rf` and
`curl | sh` blocked by pattern, a `/workspace/../etc/passwd` write
blocked by path confinement, a `.env` read blocked by forbidden
name, and a Rs 7,500 refund denied by the cap. 29/29 unit tests pass.

**Limits:** regex rules only catch patterns you wrote — a novel
attack string passes until the policy is updated (this is a policy
engine, not a classifier); it judges the *call as written*, not what
the tool does once it runs (a benign-looking command can still be
harmful — pair it with a sandbox, Day 40); budgets are per run, not
persistent across runs; and CONFIRM verdicts need a human in the
loop — there is no approval UI here, just the verdict.

## Files

- `toolcall_guard.py` — policy engine + CLI (stdlib only)
- `policy.json` — example policy for a support agent
- `examples/planned-calls.jsonl` — 16 synthetic planned calls
- `examples/decisions.jsonl` — verdicts produced by the example run
- `examples/audit.jsonl` — timestamped audit lines from the example run
- `test_toolcall_guard.py` — 29 tests
- `requirements.txt` — no third-party dependencies (Python 3.10+ stdlib)
- `LICENSE` — MIT
