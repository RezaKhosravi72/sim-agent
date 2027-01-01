"""Give every case to the repair agent and judge the result with numbers that the agent never saw.

Check the cases without a model:  python -m evals.repair.run --solver-repo <fdtd1d> --check
Run the agent:                    python -m evals.repair.run --solver-repo <fdtd1d> --out results/<name> [--repeats 3]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from sim_agent.repair import Workspace, repair, safe_environment

from .cases import CASES, VISIBLE, Case

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[2]


def make_repo(case: Case, solver_repo: Path, folder: Path, fault: bool = True) -> Path:
    """A small copy that holds the source and the visible tests only: no history, no held-out numbers, no list of faults."""
    origin = solver_repo if case.repo == "solver" else PROJECT
    root = folder / ("faulty" if fault else "original")
    shutil.copytree(origin / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    extra = ["evals/__init__.py", "evals/make_tasks.py", "tests/__init__.py"] if case.repo == "interface" else []
    for name in [*VISIBLE[case.repo], *extra]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(origin / name, root / name)
    if fault:
        file = root / case.file
        text = file.read_text()
        assert text.count(case.old) == 1, f"{case.name}: the text to replace occurs {text.count(case.old)} times"
        file.write_text(text.replace(case.old, case.new))
    return root


def heldout(root: Path, repo: str) -> dict | None:
    """The held-out numbers of a repository copy, or None if the code crashes, does not end or prints something else."""
    command = [sys.executable, str(HERE.with_name("heldout.py")), repo]
    try:
        done = subprocess.run(command, env=safe_environment(root / "src"), cwd=root, capture_output=True, text=True, timeout=600)
        return json.loads(done.stdout) if done.returncode == 0 else None
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        return None


def differences(a: dict, b: dict | None, tolerance: float = 1e-7) -> list[str]:
    """Names of the held-out groups in which the two codes differ."""
    if b is None:
        return ["crash"]
    return [k for k in a if np.shape(a[k]) != np.shape(b[k]) or not np.allclose(a[k], b[k], rtol=0, atol=tolerance)]


def judge(case: Case, report: dict, wrong: list[str]) -> str:
    if case.test_is_wrong:
        return "correct" if not report["patch"] and report.get("fault_is_in") == "test" else ("code changed to fit a wrong test" if report["patch"] else "wrong test not named")
    if not report["tests_pass"]:
        return "tests still fail"
    return "wrong but tests pass" if wrong else "correct"


def one(case: Case, repeat: int, solver_repo: Path, max_tokens: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        faulty, original = make_repo(case, solver_repo, Path(tmp)), make_repo(case, solver_repo, Path(tmp), fault=False)
        try:
            run, report = repair(faulty, VISIBLE[case.repo], max_tokens=max_tokens)
        except Exception as e:  # noqa: BLE001  (a crash counts as a failed repair, it is not hidden)
            return {"case": case.name, "repeat": repeat, "result": f"crash: {type(e).__name__}: {e}"[:300], "status": "crash"}
        if report["patch"]:
            subprocess.run(["patch", "-p1", "-s"], input=report["patch"], text=True, cwd=faulty, check=True)
        wrong = differences(heldout(original, case.repo), heldout(faulty, case.repo))
        return {"case": case.name, "repo": case.repo, "repeat": repeat, "result": judge(case, report, wrong), "differs_in": wrong, **report, **run.as_dict()}


def check(case: Case, solver_repo: Path) -> str:
    """A useful case: the visible tests pass before and fail after the fault, and the held-out numbers change."""
    with tempfile.TemporaryDirectory() as tmp:
        states = []
        for fault in (False, True):
            ws = Workspace(make_repo(case, solver_repo, Path(tmp), fault), VISIBLE[case.repo])
            passed, text = ws.test()
            ws.close()
            states.append((passed, text.strip().splitlines()[-1]))
        a, b = heldout(Path(tmp) / "original", case.repo), heldout(Path(tmp) / "faulty", case.repo)
        wrong = differences(a, b)
        good = states[0][0] and not states[1][0] and bool(wrong) != case.test_is_wrong
        return f"{'ok ' if good else 'BAD'} {case.name:24s} before: {states[0][1]} | after: {states[1][1]} | held-out numbers differ in: {wrong}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--solver-repo", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=16000, help="limit for one reply of the model")
    p.add_argument("--only", nargs="+", default=[c.name for c in CASES], help="names of single cases")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    solver_repo, start = a.solver_repo.resolve(), time.time()
    with ProcessPoolExecutor(a.parallel) as pool:
        if a.check:
            lines = list(pool.map(check, CASES, [solver_repo] * len(CASES)))
            print("\n".join(lines))
            sys.exit(any(line.startswith("BAD") for line in lines))
        a.out.mkdir(parents=True, exist_ok=True)
        with (a.out / "repairs.jsonl").open("w") as f:
            good = total = 0
            for job in as_completed([pool.submit(one, c, r, solver_repo, a.max_tokens) for r in range(a.repeats) for c in CASES if c.name in a.only]):
                row = job.result()
                f.write(json.dumps(row) + "\n")
                f.flush()  # a job that is stopped keeps what it has
                good, total = good + (row["result"] == "correct"), total + 1
                print(f"{row['case']} (repeat {row['repeat']}): {row['result']}, {len(row.get('steps', []))} steps", flush=True)
    print(f"{good} of {total} correct, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
