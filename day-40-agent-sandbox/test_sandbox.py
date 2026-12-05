"""Tests for sandbox.py. Run: python3 test_sandbox.py

Each test shells out to sandbox.py as a subprocess, exactly as a user
would, with generous timeouts so a slow CI box still passes.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SANDBOX = os.path.join(HERE, "sandbox.py")


def run_cli(*args, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, SANDBOX, *args],
        capture_output=True, text=True, timeout=60, env=env,
    )
    return proc


def run_json(*args, env_extra=None):
    proc = run_cli(*args, "--json", env_extra=env_extra)
    return proc, json.loads(proc.stdout)


class TestHappyPath(unittest.TestCase):
    def test_hello_ok(self):
        proc, report = run_json("samples/hello.py")
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(report["verdict"], "ok")
        self.assertIn("hello from the sandbox", report["stdout"])
        self.assertIn("4", report["stdout"])

    def test_calc_ok(self):
        proc, report = run_json("samples/calc.py")
        self.assertEqual(report["verdict"], "ok")
        self.assertIn("sum of squares: 333333283333335000000", report["stdout"])

    def test_code_flag(self):
        proc, report = run_json("--code", "print('inline works')")
        self.assertEqual(report["verdict"], "ok")
        self.assertIn("inline works", report["stdout"])

    def test_syntax_error_is_error_not_ok(self):
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write("def broken(:\n")
            path = fh.name
        try:
            proc, report = run_json(path)
        finally:
            os.unlink(path)
        self.assertEqual(report["verdict"], "blocked")
        self.assertIn("syntax error", report["reason"])
        self.assertEqual(proc.returncode, 2)


class TestStaticScan(unittest.TestCase):
    def test_socket_import_blocked(self):
        proc, report = run_json("samples/evil.py")
        self.assertEqual(report["verdict"], "blocked")
        self.assertIn("socket", report["reason"])
        self.assertEqual(proc.returncode, 2)

    def test_os_system_blocked(self):
        proc, report = run_json("samples/shell.py")
        self.assertEqual(report["verdict"], "blocked")
        self.assertIn("os.system", report["reason"])

    def test_eval_blocked(self):
        proc, report = run_json("--code", "eval('1 + 1')")
        self.assertEqual(report["verdict"], "blocked")

    def test_subprocess_import_blocked(self):
        proc, report = run_json("--code", "import subprocess")
        self.assertEqual(report["verdict"], "blocked")

    def test_urllib_blocked(self):
        proc, report = run_json("--code", "from urllib.request import urlopen")
        self.assertEqual(report["verdict"], "blocked")

    def test_plain_os_allowed(self):
        # os itself is allowed (path work); only the dangerous calls are not.
        proc, report = run_json("--code",
                                "import os\nprint(os.path.join('a', 'b'))")
        self.assertEqual(report["verdict"], "ok")
        self.assertIn("a/b", report["stdout"])


class TestResourceLimits(unittest.TestCase):
    def test_infinite_loop_times_out(self):
        proc, report = run_json("samples/loop.py", "--timeout", "2")
        self.assertEqual(report["verdict"], "timeout")
        self.assertEqual(proc.returncode, 3)
        self.assertLess(report["wall_seconds"], 10)

    def test_memory_hog_reports_memory(self):
        proc, report = run_json("samples/hog.py", "--max-memory-mb", "128",
                                "--timeout", "20")
        self.assertEqual(report["verdict"], "memory")
        self.assertEqual(proc.returncode, 3)
        self.assertIn("MemoryError", report["stderr"])

    def test_cpu_limit(self):
        # Bounded-memory busy loop: small ints only, so the CPU limit
        # fires before any memory limit can.
        proc, report = run_json(
            "--code", "x = 0\nwhile True:\n    x = (x + 1) % 1000",
            "--max-cpu", "1", "--timeout", "30")
        self.assertEqual(report["verdict"], "cpu-limit")
        self.assertEqual(proc.returncode, 3)

    def test_file_size_limit(self):
        proc, report = run_json("samples/filelimit.py", "--max-file-mb", "1",
                                "--timeout", "20")
        self.assertEqual(report["verdict"], "file-limit")
        self.assertEqual(proc.returncode, 3)


class TestIsolation(unittest.TestCase):
    def test_env_secret_not_visible(self):
        proc, report = run_json(
            "samples/envcheck.py",
            env_extra={"SANDBOX_TEST_SECRET": "do-not-leak"})
        self.assertEqual(report["verdict"], "ok")
        self.assertIn("SECRET seen by snippet: False", report["stdout"])

    def test_file_write_stays_in_sandbox(self):
        proc, report = run_json("samples/write.py", "--keep-workdir")
        self.assertEqual(report["verdict"], "ok")
        self.assertIn("out.txt", report["files_created"])
        workdir = report["workdir"]
        self.assertTrue(workdir and os.path.isdir(workdir))
        with open(os.path.join(workdir, "out.txt")) as fh:
            self.assertEqual(fh.read(), "written inside the sandbox\n")
        # And it must NOT exist in the project directory.
        self.assertFalse(os.path.exists(os.path.join(HERE, "out.txt")))
        # Clean up the kept workdir.
        for name in os.listdir(workdir):
            os.remove(os.path.join(workdir, name))
        os.rmdir(workdir)

    def test_workdir_removed_by_default(self):
        proc, report = run_json("samples/write.py")
        self.assertIsNone(report["workdir"])
        self.assertEqual(report["files_created"], [])


class TestJsonReportShape(unittest.TestCase):
    def test_report_keys(self):
        _, report = run_json("samples/hello.py")
        for key in ("verdict", "returncode", "stdout", "stderr",
                    "wall_seconds", "peak_rss_kb", "truncated", "workdir",
                    "files_created"):
            self.assertIn(key, report)

    def test_missing_file_is_usage_error(self):
        proc = run_cli("samples/does-not-exist.py")
        self.assertEqual(proc.returncode, 4)
        self.assertIn("cannot read", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
