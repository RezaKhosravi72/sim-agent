"""Speed of both codes, stored for every version, so that a change that makes a code slower is noticed.

Unit for the FDTD code: million cell updates per second (cells x time steps / seconds).
Each number is the median of 5 runs, because single runs on a shared machine scatter.

Run:                    python benchmarks/speed.py --out speed.json
Compare with a stored:  python benchmarks/speed.py --out speed.json --reference old.json --allowed-loss 0.3
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

from fdtd1d import TFSF, GaussianPulse, Grid1D, Solver1D

from sim_agent.codes import run_transfer_matrix
from sim_agent.interface import Stack


def fdtd_rate(cells: int, updates: float = 2e7) -> float:
    grid = Grid1D(cells, 0.01, 0.95)
    solver = Solver1D(grid, tfsf=TFSF(grid, GaussianPulse(), 10))
    steps = int(updates / cells)
    start = time.perf_counter()
    solver.run(steps, probes={"r": 20})
    return cells * steps / (time.perf_counter() - start) / 1e6


def transfer_matrix_rate(layers: int = 200, waves: int = 2000) -> float:
    """Million layer matrices per second, including the files between the codes."""
    stack = Stack(tuple(500 + 0.1 * i for i in range(waves)), ((60.0, 2.4), (100.0, 1.46)) * (layers // 2))
    start = time.perf_counter()
    run_transfer_matrix(stack)
    return layers * waves / (time.perf_counter() - start) / 1e6


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--allowed-loss", type=float, default=0.3)
    a = p.parse_args()
    run_transfer_matrix(Stack((600.0,)))  # compile first, so that the compiler is not measured
    jobs = {f"fdtd, {n} cells": (lambda n=n: fdtd_rate(n)) for n in (1_000, 10_000, 100_000, 1_000_000)}
    jobs["transfer matrix"] = transfer_matrix_rate
    rates = {name: round(statistics.median(job() for _ in range(5)), 1) for name, job in jobs.items()}
    a.out.write_text(json.dumps({"machine": platform.processor() or platform.machine(), "million_updates_per_second": rates}, indent=1) + "\n")
    print(a.out.read_text())
    if a.reference and a.reference.exists():
        old = json.loads(a.reference.read_text())["million_updates_per_second"]
        slow = {k: (old[k], v) for k, v in rates.items() if k in old and v < (1 - a.allowed_loss) * old[k]}
        if slow:
            sys.exit(f"slower than the reference (old, new): {slow}")


if __name__ == "__main__":
    main()
