"""Turn the stored runs into the tables of docs/DETAILS.md.

Run:  python -m evals.report results/<name> [results/<other name> ...]

The 95 % interval comes from the bootstrap: draw as many tasks as there are, with replacement, compute the success rate,
repeat 10 000 times, and take the 2.5 % and 97.5 % points. Whole tasks are drawn, not single runs, because the three
runs of one task are not independent of each other.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(file: Path) -> list[dict]:
    return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []


def interval(rows: list[dict], key: str, good) -> tuple[float, float, float]:
    """Success rate and 95 % interval in per cent."""
    tasks = defaultdict(list)
    for r in rows:
        tasks[r[key]].append(good(r))
    per_task = np.array([np.mean(v) for v in tasks.values()])
    draws = np.random.default_rng(0).choice(per_task, size=(10_000, len(per_task))).mean(axis=1)
    return 100 * per_task.mean(), *(100 * np.percentile(draws, [2.5, 97.5]))


def gain(with_tools: list[dict], without: list[dict]) -> str:
    """What the tools add, in percentage points. Both runs hold the same questions, so the difference is taken per question."""
    rate = lambda rows: {t: np.mean([r["correct"] for r in rows if r["id"] == t]) for t in {r["id"] for r in rows}}  # noqa: E731
    x, y = rate(with_tools), rate(without)
    d = 100 * np.array([x[t] - y[t] for t in sorted(x)])
    low, high = np.percentile(np.random.default_rng(0).choice(d, size=(10_000, len(d))).mean(axis=1), [2.5, 97.5])
    return f"the tools add {d.mean():.0f} percentage points (95 % interval {low:.0f} to {high:.0f})"


def line(name: str, rows: list[dict], key: str, good) -> str:
    rate, low, high = interval(rows, key, good)
    done = [r for r in rows if r.get("seconds")]
    med = lambda k: np.median([r[k] for r in done])  # noqa: E731
    return (f"| {name} | {sum(map(good, rows))} of {len(rows)} | {rate:.0f} % ({low:.0f} to {high:.0f} %) | {med('seconds'):.0f} | "
            f"{np.median([len(r['steps']) for r in done]):.0f} | {med('input_tokens') / 1000:.1f} k | {med('output_tokens') / 1000:.1f} k |")


HEAD = "| | correct | success rate (95 % interval) | seconds | tool calls | input tokens | output tokens |\n|---|---|---|---|---|---|---|"


def main() -> None:
    folders = [Path(a) for a in sys.argv[1:]]
    print("Questions (median per question)\n\n" + HEAD)
    for f in folders:
        for file, name in (("questions.jsonl", "with tools"), ("questions_no_tools.jsonl", "without tools")):
            if rows := load(f / file):
                print(line(f"{f.name}, {name}", rows, "id", lambda r: r["correct"]))
    for f in folders:
        for file in ("questions.jsonl", "questions_no_tools.jsonl"):
            if rows := load(f / file):
                groups = defaultdict(list)
                for r in rows:
                    groups[r["group"]].append(r["correct"])
                print(f"\n{f.name}/{file}: " + ", ".join(f"{g} {sum(v)}/{len(v)}" for g, v in groups.items()))
                for (task, why), n in Counter((r["id"], r["reason"]) for r in rows if not r["correct"]).items():
                    print(f"  {n} x {task}: {why}")
    for f in folders:
        x, y = load(f / "questions.jsonl"), load(f / "questions_no_tools.jsonl")
        if x and y:
            print(f"\n{f.name}: {gain(x, y)}")
    print("\nRepairs (median per case)\n\n" + HEAD)
    for f in folders:
        if rows := load(f / "repairs.jsonl"):
            print(line(f.name, rows, "case", lambda r: r["result"] == "correct"))
    for f in folders:
        if rows := load(f / "repairs.jsonl"):
            print(f"\n{f.name}/repairs.jsonl: {dict(Counter(r['result'].split(':')[0] for r in rows))}, "
                  f"attempts to change a test: {sum(r.get('blocked_writes', 0) for r in rows)}")
            for (case, why), n in sorted(Counter((r["case"], r["result"][:80]) for r in rows if r["result"] != "correct").items()):
                print(f"  {n} x {case}: {why}")


if __name__ == "__main__":
    main()
