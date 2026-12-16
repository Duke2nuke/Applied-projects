#!/usr/bin/env python3
"""Create a synthetic demo repo (backdated commits) and run branch-sweeper on it.

Usage: python examples/make_demo_repo.py [target-dir]
Creates <target-dir>/demo-repo with: main, feature/login (merged 40d ago),
experiment/old-parser (unmerged, 120d old), feature/search (active, 2d old).
All data is synthetic; nothing real is touched.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

DAY = 86400


def git(repo, *args, days_ago=0):
    env = dict(os.environ)
    when = str(int(time.time()) - days_ago * DAY)
    env.update(
        GIT_AUTHOR_DATE=f"@{when} +0000",
        GIT_COMMITTER_DATE=f"@{when} +0000",
        GIT_AUTHOR_NAME="Demo",
        GIT_AUTHOR_EMAIL="demo@example.com",
        GIT_COMMITTER_NAME="Demo",
        GIT_COMMITTER_EMAIL="demo@example.com",
    )
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


def main():
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ".") / "demo-repo"
    target.mkdir(parents=True, exist_ok=True)
    git(target, "init", "-b", "main")
    (target / "app.txt").write_text("v1\n")
    git(target, "add", "."); git(target, "commit", "-m", "initial", days_ago=130)
    git(target, "checkout", "-b", "feature/login")
    (target / "login.txt").write_text("login\n")
    git(target, "add", "."); git(target, "commit", "-m", "login", days_ago=40)
    git(target, "checkout", "main")
    git(target, "merge", "--no-ff", "feature/login", "-m", "merge login", days_ago=39)
    git(target, "checkout", "-b", "experiment/old-parser")
    (target / "parser.txt").write_text("wip\n")
    git(target, "add", "."); git(target, "commit", "-m", "parser wip", days_ago=120)
    git(target, "checkout", "main")
    git(target, "checkout", "-b", "feature/search")
    (target / "search.txt").write_text("search\n")
    git(target, "add", "."); git(target, "commit", "-m", "search", days_ago=2)
    git(target, "checkout", "main")
    print(f"demo repo created at {target}\n")
    sweeper = Path(__file__).parent.parent / "branch_sweeper.py"
    subprocess.run([sys.executable, str(sweeper), str(target)], check=False)


if __name__ == "__main__":
    main()
