"""Ask all questions several times and store every run.

Run:  python -m evals.run_questions --out results/<name> [--repeats 3] [--parallel 8] [--no-tools]
With --no-tools the model gets the same questions, but no simulation code. This shows what the codes add.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from sim_agent.agent import run_agent
from sim_agent.ask import ask
from sim_agent.tools import submit_answer

from .grade import grade

ALONE = """You answer questions about light and flat layers. You have no simulation code and no calculator.
The questions are about normal incidence and materials without absorption. If a question needs something else, or if a needed
value is missing, call submit_answer with can_be_computed = false. Otherwise work out the number and finish with submit_answer."""


def one(task: dict, repeat: int, tools: bool) -> dict:
    try:
        run = (ask(task["question"]) if tools else run_agent(task["question"], ALONE, [], submit_answer)).as_dict()
    except Exception as e:  # noqa: BLE001  (a crash counts as a failed run, it is not hidden)
        run = {"status": f"crash: {type(e).__name__}: {e}"[:300], "final": None, "steps": [], "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
    correct, reason = grade(task, run)
    return {"id": task["id"], "group": task["group"], "repeat": repeat, "correct": correct, "reason": reason, **run}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", choices=["development", "final"], default="development")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--no-tools", action="store_true")
    a = p.parse_args()
    tasks = json.loads(Path(__file__).with_name(f"tasks_{a.tasks}.json").read_text())
    file = a.out / ("questions_no_tools.jsonl" if a.no_tools else "questions.jsonl")
    a.out.mkdir(parents=True, exist_ok=True)
    start, rows = time.time(), []
    with ProcessPoolExecutor(a.parallel) as pool, file.open("w") as f:
        jobs = [pool.submit(one, t, r, not a.no_tools) for r in range(a.repeats) for t in tasks]
        for job in as_completed(jobs):
            row = job.result()
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()  # a job that is stopped keeps what it has
            if not row["correct"]:
                print(f"{row['id']} (repeat {row['repeat']}): {row['reason']}", flush=True)
    print(f"{file}: {sum(r['correct'] for r in rows)} of {len(rows)} correct, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
