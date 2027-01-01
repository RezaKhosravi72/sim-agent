"""The two simulation codes, called in the same way: Stack in, Result out.

run_fdtd              the fdtd1d solver (Python): Maxwell's equations step by step in time
run_transfer_matrix   transfer_matrix.cpp (C++): a product of 2 x 2 matrices, called through files
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from fdtd1d import TFSF, GaussianPulse, Grid1D, Solver1D

from .interface import InputError, Result, Stack, read_result, write_stack

MAX_UPDATES = 4e9  # cells x time steps of one run: about a minute


# ---------------------------------------------------------------- FDTD (Python)
def run_fdtd(stack: Stack, cells: int = 60) -> Result:
    """R and T at all wavelengths from one short light pulse. `cells` = grid cells per shortest wavelength in the material."""
    if stack.n_left != 1.0:
        raise InputError("the FDTD code needs n_left = 1 (its boundary condition assumes vacuum). Use the transfer-matrix code instead.")
    wait = 8.0  # how long the light may bounce in the layers, in round trips
    for _ in range(7):
        result, rest = _fdtd_once(stack, cells, wait)
        if rest < 1e-5:  # the field has decayed: nothing was cut off
            return result
        wait *= 2
    raise InputError("the light stays too long in this structure for the FDTD code. Use the transfer-matrix code instead.")


def _fdtd_once(stack: Stack, cells: int, wait: float) -> tuple[Result, float]:
    um = 1e-3  # fdtd1d uses micrometres and c = 1
    f = 1.0 / (np.array(stack.wavelengths_nm) * um)
    d = np.array([l[0] for l in stack.layers]) * um
    n = np.array([l[1] for l in stack.layers])
    dz = 1.0 / (f.max() * max([1.0, stack.n_right, *n]) * cells)

    # pulse that contains all wanted frequencies
    f0, half = 0.5 * (f.min() + f.max()), 0.5 * (f.max() - f.min())
    tau = min(1.0 / f0, 1.5 / (2 * np.pi * half)) if half > 0 else 1.0 / f0
    pulse = GaussianPulse(f0=f0, tau=tau, t0=10 * tau)

    # positions: source, reflection probe, layers, transmission probe
    i_src, i_r, i_start = 10, 20, 30
    edges = i_start * dz + np.concatenate([[0.0], np.cumsum(d)])
    i_t = int(np.ceil(edges[-1] / dz)) + 10
    optical = float(np.sum(n * d))
    t_end = 16 * tau + 2 * i_t * dz + 2 * wait * optical
    n_short = i_t + 11
    # a glass half-space on the right is made so long that nothing comes back from its end before the run is over
    n_long = n_short if stack.n_right == 1.0 else i_t + int(np.ceil(t_end / (2 * stack.n_right) / dz)) + 11
    dt = 0.95 * dz
    steps = int(np.ceil(t_end / dt))
    if steps * n_long > MAX_UPDATES:
        raise InputError("this structure is too large for the FDTD code. Use fewer or thinner layers, or the transfer-matrix code.")

    probes = {"r": i_r, "t": i_t}
    short, long = Grid1D(n_short, dz, 0.95), Grid1D(n_long, dz, 0.95)
    ref = Solver1D(short, tfsf=TFSF(short, pulse, i_src)).run(steps, probes=probes)
    eps = _permittivity(long, edges, n, stack.n_right)
    scene = Solver1D(long, eps_inf=eps, tfsf=TFSF(long, pulse, i_src)).run(steps, probes=probes)

    wave = np.exp(2j * np.pi * np.outer(f, ref.t))  # Fourier sum at exactly the wanted frequencies
    r = wave @ (scene.probes["r"] - ref.probes["r"]) / (wave @ ref.probes["r"])
    t = wave @ scene.probes["t"] / (wave @ ref.probes["t"])
    tail = max(1, steps // 20)
    rest = max(np.abs(scene.probes[k][-tail:]).max() for k in probes) / np.abs(ref.probes["r"]).max()
    R, T = np.abs(r) ** 2, stack.n_right * np.abs(t) ** 2
    return Result(stack.wavelengths_nm, tuple(map(float, R)), tuple(map(float, T))), float(rest)


def _permittivity(grid: Grid1D, edges: np.ndarray, n: np.ndarray, n_right: float) -> np.ndarray:
    """n^2 on the grid; a cell that contains an edge gets the average of both sides."""
    far = grid.length + 1.0
    z = np.concatenate([[-1.0], edges, [far]])
    values = np.concatenate([[1.0], n**2, [n_right**2]])
    total = np.concatenate([[0.0], np.cumsum(values * np.diff(z))])  # integral of n^2 up to each edge
    side = np.concatenate([grid.z_e - grid.dz / 2, [grid.z_e[-1] + grid.dz / 2]])
    eps = np.diff(np.interp(side, z, total)) / grid.dz
    eps[0] = eps[-1] = 1.0  # the boundary condition needs vacuum in the last cell
    return eps


# ---------------------------------------------------------------- transfer matrix (C++)
@lru_cache(maxsize=1)
def transfer_matrix_binary() -> Path:
    """Path of the compiled C++ code. It is compiled at the first call if it does not exist yet."""
    given = os.environ.get("SIM_AGENT_TMM")
    if given:
        return Path(given)
    source = Path(__file__).with_name("transfer_matrix.cpp")
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise RuntimeError("no C++ compiler found; install g++ or set SIM_AGENT_TMM to the compiled binary")
    folder = Path(os.environ.get("SIM_AGENT_BUILD", Path(tempfile.gettempdir()) / f"sim-agent-{os.getuid()}"))
    version = hashlib.sha256(source.read_bytes() + compiler.encode()).hexdigest()[:12]  # new source or compiler, new file
    binary = folder / f"transfer_matrix-{version}"
    if not binary.exists():
        options = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
        # store where this compiler keeps its C++ library: on a cluster it is found only while the compiler module is loaded
        library = subprocess.run([compiler, "-print-file-name=libstdc++.so"], capture_output=True, text=True).stdout.strip()
        if os.path.isabs(library):
            options.append(f"-Wl,-rpath,{Path(library).resolve().parent}")
        folder.mkdir(parents=True, exist_ok=True)
        new = folder / f"{binary.name}.{os.getpid()}"
        done = subprocess.run([compiler, *options, "-o", str(new), str(source)], capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"the C++ code does not compile with {compiler}: {done.stderr.strip()[-1500:]}")
        new.replace(binary)  # one step, so that parallel processes never see half a file
    return binary


def run_transfer_matrix(stack: Stack) -> Result:
    with tempfile.TemporaryDirectory() as tmp:
        given, wanted = Path(tmp) / "in.txt", Path(tmp) / "out.txt"
        write_stack(given, stack)
        done = subprocess.run([str(transfer_matrix_binary()), str(given), str(wanted)], capture_output=True, text=True, timeout=60)
        if done.returncode != 0:
            raise RuntimeError(done.stderr.strip())
        return read_result(wanted)
