#!/usr/bin/env python3
"""agent-sandbox: run agent-generated Python under guardrails.

An AI coding agent routinely produces code no human has reviewed, and the
default is to run it with the user's full permissions. This tool is the
cheap, local guardrail layer in front of that: a static scan plus OS
resource limits plus an isolated working directory, so a buggy or mildly
hostile snippet fails loudly instead of eating your machine, your files,
or your network.

What it does, in order:
  1. Static scan (AST) of the code: blocks network/subprocess/shell
     imports, eval/exec/__import__/compile, and os.system-style calls.
     File writes are allowed but confined: the snippet runs in a fresh
     temporary directory, so anything it writes lands there, not in
     your project, and RLIMIT_FSIZE caps how much it can write.
  2. Runs the code in a fresh temporary directory as a child process
     with a stripped environment (no inherited secrets, no API keys).
  3. Enforces limits with setrlimit: CPU seconds, address-space memory,
     max file size, no core dumps; plus a wall-clock timeout that kills
     the whole process group.
  4. Reports a JSON verdict: ok / blocked / timeout / cpu-limit /
     memory / file-limit / error, with stdout, stderr, wall time and
     peak RSS.

What it is NOT: a security boundary. A determined attacker can escape
a pure-Python sandbox (e.g. via the os module, which this tool allows
for ordinary file/path work). For truly untrusted code, use a microVM
(Firecracker / E2B / Kata) or gVisor. This tool is for semi-trusted,
agent-generated code where the realistic threats are runaway loops,
memory hogs, accidental file writes, leaked env secrets, and casual
network/subprocess abuse — the failures that actually happen daily.

Usage:
    python3 sandbox.py samples/hello.py
    python3 sandbox.py --code "print(2 + 2)"
    python3 sandbox.py samples/loop.py --timeout 2 --json
    python3 sandbox.py samples/evil.py --json
"""

import argparse
import ast
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

# Modules whose import is refused outright. Network, subprocess/shell,
# and serialisation/exec helpers an agent snippet has no business using.
BANNED_MODULES = {
    "socket", "socketserver", "subprocess", "ctypes", "multiprocessing",
    "urllib", "urllib.request", "urllib.parse", "http", "http.client",
    "ftplib", "smtplib", "telnetlib", "webbrowser", "shutil", "pty",
    "requests", "aiohttp", "paramiko", "xmlrpc", "xmlrpc.client",
    "asyncio.subprocess", "os.system",
}

# Bare names that are never allowed as calls: dynamic code execution.
BANNED_CALL_NAMES = {"eval", "exec", "__import__", "compile", "breakpoint"}

# Attribute calls that are shell/process escapes, e.g. os.system(...).
BANNED_ATTRS = {
    ("os", "system"), ("os", "popen"), ("os", "execv"), ("os", "execl"),
    ("os", "execve"), ("os", "execlp"), ("os", "execvp"), ("os", "execvpe"),
    ("os", "execlpe"), ("os", "spawnl"), ("os", "spawnlp"), ("os", "spawnv"),
    ("os", "spawnvp"), ("os", "spawnlpe"), ("os", "spawnvpe"),
    ("os", "fork"), ("os", "forkpty"), ("os", "kill"), ("os", "killpg"),
    ("os", "remove"), ("os", "unlink"), ("os", "rmdir"), ("os", "rename"),
    ("os", "chmod"), ("os", "chown"), ("os", "symlink"), ("os", "link"),
    ("os", "truncate"), ("os", "makedirs"), ("os", "mkdir"),
    ("os", "putenv"), ("os", "unsetenv"), ("os", "setuid"), ("os", "setgid"),
    ("os", "chdir"), ("os", "chroot"), ("os", "fdopen"), ("os", "open"),
    ("os", "write"), ("os", "sendfile"),
}


class Blocked(Exception):
    """Raised by the static scan with a human-readable reason."""


def _module_base(name):
    """Top-level dotted prefix, e.g. 'urllib.request' -> 'urllib.request'."""
    return name


def scan_source(source, filename="<code>"):
    """Static AST scan. Raises Blocked on the first disallowed construct."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise Blocked(f"syntax error: {exc.msg} (line {exc.lineno})")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _module_base(alias.name) in BANNED_MODULES:
                    raise Blocked(f"import of banned module '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module and _module_base(node.module) in BANNED_MODULES:
                raise Blocked(f"import from banned module '{node.module}'")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in BANNED_CALL_NAMES:
                raise Blocked(f"call to banned builtin '{func.id}()'")
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if (func.value.id, func.attr) in BANNED_ATTRS:
                    raise Blocked(
                        f"call to banned function '{func.value.id}.{func.attr}()'"
                    )
            # __import__ / eval reached via attribute, e.g. builtins.eval
            if isinstance(func, ast.Attribute) and func.attr in BANNED_CALL_NAMES:
                raise Blocked(f"call to banned builtin '{func.attr}()'")
    return True


def _set_limits(max_cpu_s, max_memory_mb, max_file_mb):
    """Pre-exec limits applied in the child process only."""
    resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_s, max_cpu_s))
    resource.setrlimit(
        resource.RLIMIT_AS, (max_memory_mb * 1024 * 1024, max_memory_mb * 1024 * 1024)
    )
    resource.setrlimit(
        resource.RLIMIT_FSIZE, (max_file_mb * 1024 * 1024, max_file_mb * 1024 * 1024)
    )
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


# Tiny bootstrap run inside the sandbox. CPython ignores SIGXCPU/SIGXFSZ
# by default, which would turn a CPU/file-size limit breach into an
# undiagnosable SIGKILL; the runner converts them into distinct exit
# codes (124 = CPU limit, 125 = file-size limit) so the verdict is exact.
_RUNNER = '''\
import os, runpy, signal, sys

def _limit_handler(signum, frame):
    os._exit(124 if signum == signal.SIGXCPU else 125)

signal.signal(signal.SIGXCPU, _limit_handler)
try:
    signal.signal(signal.SIGXFSZ, _limit_handler)
except (ValueError, OSError, AttributeError):
    pass
runpy.run_path(sys.argv[1], run_name="__main__")
'''


def run_sandboxed(source, *, timeout, max_cpu_s, max_memory_mb, max_file_mb,
                   max_output_kb, keep_workdir):
    """Run source in the sandbox. Returns a report dict."""
    workdir = tempfile.mkdtemp(prefix="agent-sandbox-")
    script_path = os.path.join(workdir, "snippet.py")
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(source)
    runner_path = os.path.join(workdir, "_runner.py")
    with open(runner_path, "w", encoding="utf-8") as fh:
        fh.write(_RUNNER)

    # Stripped environment: no inherited secrets, tokens, or API keys.
    child_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }

    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    start = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-I", "-s", runner_path, script_path],
        cwd=workdir,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=lambda: _set_limits(max_cpu_s, max_memory_mb, max_file_mb),
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        timed_out = True
    wall = time.monotonic() - start
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_rss_kb = max(ru_after, ru_before)

    limit = max_output_kb * 1024
    stdout = out.decode("utf-8", errors="replace")
    stderr = err.decode("utf-8", errors="replace")
    truncated = len(out) > limit or len(err) > limit
    if len(out) > limit:
        stdout = stdout[:limit] + f"\n... [stdout truncated at {max_output_kb} KiB]"
    if len(err) > limit:
        stderr = stderr[:limit] + f"\n... [stderr truncated at {max_output_kb} KiB]"

    if timed_out:
        verdict = "timeout"
    elif proc.returncode == 124:
        verdict = "cpu-limit"
    elif proc.returncode == 125:
        verdict = "file-limit"
    elif "MemoryError" in stderr:
        verdict = "memory"
    elif proc.returncode == -signal.SIGKILL and wall >= max_cpu_s - 0.5:
        # CPU-limit kill. CPython ignores SIGXCPU, so when the RLIMIT_CPU
        # budget is spent the kernel escalates to SIGKILL instead of
        # delivering the signal to our handler; the giveaway is that the
        # child survived right up to (not before) its CPU budget.
        verdict = "cpu-limit"
    elif proc.returncode in (-signal.SIGKILL, -signal.SIGSEGV):
        verdict = "memory"
    elif proc.returncode == 0:
        verdict = "ok"
    else:
        verdict = "error"

    files = sorted(n for n in os.listdir(workdir)
                   if n not in ("snippet.py", "_runner.py")) if keep_workdir else []
    if not keep_workdir:
        shutil.rmtree(workdir, ignore_errors=True)

    return {
        "verdict": verdict,
        "returncode": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "wall_seconds": round(wall, 3),
        "peak_rss_kb": peak_rss_kb,
        "truncated": truncated,
        "workdir": workdir if keep_workdir else None,
        "files_created": files,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run agent-generated Python under guardrails "
                    "(static scan + resource limits + isolated cwd).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("file", nargs="?", help="Python file to run")
    group.add_argument("--code", help="Python source to run, as a string")
    parser.add_argument("--timeout", type=float, default=5,
                        help="wall-clock timeout in seconds (default 5)")
    parser.add_argument("--max-cpu", type=int, default=10,
                        help="CPU-seconds limit (default 10)")
    parser.add_argument("--max-memory-mb", type=int, default=256,
                        help="address-space limit in MiB (default 256)")
    parser.add_argument("--max-file-mb", type=int, default=10,
                        help="max size of any file the snippet writes (default 10)")
    parser.add_argument("--max-output-kb", type=int, default=64,
                        help="truncate stdout/stderr beyond this (default 64)")
    parser.add_argument("--json", action="store_true",
                        help="print the full report as JSON")
    parser.add_argument("--keep-workdir", action="store_true",
                        help="keep the temp working dir and report its path")
    args = parser.parse_args(argv)

    if args.file:
        try:
            with open(args.file, encoding="utf-8") as fh:
                source = fh.read()
        except OSError as exc:
            print(f"cannot read {args.file}: {exc}", file=sys.stderr)
            return 4
        label = args.file
    else:
        source = args.code
        label = "<code>"

    try:
        scan_source(source, filename=label)
    except Blocked as exc:
        report = {"verdict": "blocked", "reason": str(exc),
                  "returncode": None, "stdout": "", "stderr": "",
                  "wall_seconds": 0.0, "peak_rss_kb": 0,
                  "truncated": False, "workdir": None, "files_created": []}
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"BLOCKED: {exc}")
        return 2

    report = run_sandboxed(
        source, timeout=args.timeout, max_cpu_s=args.max_cpu,
        max_memory_mb=args.max_memory_mb, max_file_mb=args.max_file_mb,
        max_output_kb=args.max_output_kb, keep_workdir=args.keep_workdir,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"verdict: {report['verdict']} "
              f"(exit {report['returncode']}, {report['wall_seconds']}s, "
              f"peak RSS {report['peak_rss_kb'] // 1024} MiB)")
        if report["stdout"]:
            print("--- stdout ---")
            print(report["stdout"], end="")
        if report["stderr"]:
            print("--- stderr ---")
            print(report["stderr"], end="")
        if report["files_created"]:
            print(f"--- files created in sandbox: {report['files_created']}")

    return {"ok": 0, "error": 1, "timeout": 3, "cpu-limit": 3,
            "memory": 3, "file-limit": 3}[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
