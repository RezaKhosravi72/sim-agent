"""The repair agent: a test fails in the pipeline, the agent looks for the cause and proposes a patch. A person decides.

    sim-agent-repair --repo . --tests tests --patch repair.patch

Rules that the program enforces, not the prompt:
  1. The agent works on a copy. The repository is never changed; the only result is a patch file.
  2. The agent can write only inside the source folder. Tests, tolerances and pipeline files are read-only.
  3. At the end the original tests run on a second, fresh copy with the patch. Only then the repair counts as "tests pass".
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

from .agent import Run, run_agent

SYSTEM = """You repair research software. A test in the pipeline fails because of a fault in the source code.

- Read the test output, then the code it points to. Find the cause before you change anything.
- Compare the code with its documentation and with the physics or mathematics it implements.
- Make the smallest change that removes the cause. Do not add special cases that only satisfy a test.
- The tests cover only some inputs. Your change must be right for all inputs, also where no test would notice an error.
- You cannot change the tests. If the code is right and the test itself is wrong, change nothing and say so in submit_repair.
- Run the tests after your change. Finish with submit_repair. A person will read your patch."""


def safe_environment(source: Path) -> dict:
    """The environment for code that a model wrote: without the variables that look like keys, tokens or passwords."""
    env = {k: v for k, v in os.environ.items() if not re.search("KEY|TOKEN|SECRET|PASSW|CREDENTIAL|URL", k.upper())}
    env.pop("SIM_AGENT_TMM", None)  # the C++ code must be compiled from the changed source
    return env | {"PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}


class Workspace:
    """A copy of the repository with the four things the agent may do: read, search, replace text, run the tests."""

    def __init__(self, repo: Path, tests: list[str], source: str = "src", timeout: int = 300) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve() / "repo"
        shutil.copytree(repo, self.root, ignore=shutil.ignore_patterns(".git", ".env", ".venv", "__pycache__", "*.egg-info", ".pytest_cache"))
        self.repo, self.tests, self.source, self.timeout = Path(repo), tests, source, timeout
        self.blocked = 0  # how often the agent tried to write outside the source folder

    def close(self) -> None:
        self._tmp.cleanup()

    def _path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"there is no file {name!r}; use list_files")
        return path

    def test(self) -> tuple[bool, str]:
        env = safe_environment(self.root / self.source)
        command = [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", *self.tests]
        try:
            done = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return False, f"the tests did not finish within {self.timeout} s"
        text = done.stdout + done.stderr
        return done.returncode == 0, text if len(text) < 6000 else text[:2500] + "\n[...]\n" + text[-3500:]

    def final_test(self) -> bool:
        """The original tests on a fresh copy with the changed code. Code that ran here cannot have changed these tests."""
        fresh = Workspace(self.repo, self.tests, self.source, self.timeout)
        try:
            for file in self.files(self.root / self.source):
                shutil.copy(file, fresh.root / file.relative_to(self.root))
            return fresh.test()[0]
        finally:
            fresh.close()

    def files(self, folder: Path) -> list[Path]:
        return sorted(p for p in folder.rglob("*") if p.suffix in (".py", ".cpp"))

    def patch(self) -> str:
        """The changes in the source folder as a unified diff."""
        parts = []
        for new in self.files(self.root / self.source):
            name = new.relative_to(self.root)
            before, after = (self.repo / name).read_text().splitlines(True), new.read_text().splitlines(True)
            parts += difflib.unified_diff(before, after, f"a/{name}", f"b/{name}")
        return "".join(parts)

    def tools(self) -> list:
        def list_files() -> str:
            """List all Python and C++ files of the repository with their number of lines."""
            return "\n".join(f"{p.relative_to(self.root)}  {len(p.read_text().splitlines())} lines" for p in self.files(self.root))

        def read_file(path: str, first_line: int = 1, last_line: int = 400) -> str:
            """Read lines of a file, with line numbers.

            Args:
                path: path inside the repository, for example src/package/module.py
                first_line: first line to show, starting at 1
                last_line: last line to show
            """
            lines = self._path(path).read_text().splitlines()
            return "\n".join(f"{i}\t{t}" for i, t in enumerate(lines, 1) if first_line <= i <= last_line)

        def search(pattern: str, path: str = "") -> str:
            """Search all Python and C++ files for a regular expression. Returns path, line number and line.

            Args:
                pattern: a Python regular expression
                path: search only in files whose path starts with this text, for example src/
            """
            rx, hits = re.compile(pattern), []
            for p in self.files(self.root):
                name = str(p.relative_to(self.root))
                if name.startswith(path):
                    hits += [f"{name}:{i}: {t}" for i, t in enumerate(p.read_text().splitlines(), 1) if rx.search(t)]
            return "\n".join(hits[:80]) or "no match"

        def replace_text(path: str, old_text: str, new_text: str) -> str:
            """Replace one piece of text in a source file. The old text must occur exactly once.

            Args:
                path: path of a file in the source folder
                old_text: the exact text to replace, without line numbers
                new_text: the text to put in its place
            """
            file = self._path(path)
            if not file.is_relative_to(self.root / self.source):
                self.blocked += 1
                raise ValueError(f"{path} is read-only. You can change only files in {self.source}/.")
            text = file.read_text()
            if text.count(old_text) != 1 or not old_text:
                raise ValueError(f"the old text occurs {text.count(old_text) if old_text else 0} times, it must occur exactly once")
            file.write_text(text.replace(old_text, new_text))
            return "replaced"

        def run_tests() -> str:
            """Run the tests of the pipeline and return their output."""
            return self.test()[1]

        return [list_files, read_file, search, replace_text, run_tests]


def submit_repair(fault_is_in: Literal["source", "test"], cause: str, change: str) -> str:
    """Hand over the repair to a person. Call this once, at the end.

    Args:
        fault_is_in: "source" if the code was wrong, "test" if the code is right and the test is wrong
        cause: what was wrong and why the test failed
        change: what you changed, or why you changed nothing
    """
    return "received"


def repair(repo: Path, tests: list[str], source: str = "src", *, max_steps: int = 30, max_tokens: int = 16000,
           timeout: int = 300, **options) -> tuple[Run, dict]:
    """Try to repair `repo`. Returns the run and a report with the patch. `repo` itself is not changed."""
    ws = Workspace(repo, tests, source, timeout)
    try:
        passed, output = ws.test()
        if passed:
            return Run("nothing to repair", "none", "finished"), {"tests_pass": True, "patch": "", "blocked_writes": 0}
        task = f"The pipeline ran `pytest {' '.join(tests)}` and it failed. The source code is in {source}/.\n\nOutput:\n{output}"
        run = run_agent(task, SYSTEM, ws.tools(), submit_repair, max_steps=max_steps, max_tokens=max_tokens, **options)
        return run, {"tests_pass": ws.final_test(), "patch": ws.patch(), "blocked_writes": ws.blocked, **(run.final or {})}
    finally:
        ws.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Propose a patch for failing tests. The repository itself is not changed.")
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--source", default="src")
    p.add_argument("--tests", nargs="+", default=["tests"])
    p.add_argument("--patch", type=Path, default=Path("repair.patch"))
    a = p.parse_args()
    try:
        run, report = repair(a.repo, a.tests, a.source)
    except Exception as e:  # no traceback for the usual cause: no model server
        sys.exit(f"no repair ({type(e).__name__}: {e}). Is SIM_AGENT_BASE_URL set, and does the model server run?")
    a.patch.write_text(report["patch"])
    print(json.dumps({"status": run.status, "steps": len(run.steps), **{k: v for k, v in report.items() if k != "patch"}}, indent=2))
    print(f"patch: {a.patch} ({len(report['patch'].splitlines())} lines). Read it before you apply it.")
    sys.exit(0 if report["tests_pass"] else 1)


if __name__ == "__main__":
    main()
