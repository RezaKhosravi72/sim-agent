"""Numbers that the agent never sees. A repair is correct only if the repaired code gives the same numbers as the
original code, for inputs that do not occur in the visible tests.

Run inside a repository copy:  PYTHONPATH=<copy>/src python heldout.py solver|interface
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


def solver() -> dict:
    from fdtd1d import GaussianPulse, Grid1D, MaterialRegion, Solver1D, materials, seed_traveling_wave
    from fdtd1d.analytic import hill_quasifrequency, slab_invert_eps, slab_rt
    from fdtd1d.boundaries import mur1_reflection_exact
    from fdtd1d.diagnostics import spectrum
    from fdtd1d.rt import dielectric_slab_eps, two_run_rt

    out, f = {}, np.linspace(1.4, 2.4, 7)
    gold, glass = materials.drude(1.5, 6.0, 0.4), materials.lorentz(2.1, 0.9, 9.0, 0.7)
    grid, pulse = Grid1D(801, 0.01, 0.8), GaussianPulse(f0=1.8, tau=0.3, t0=3.5)
    where = dict(i_f=60, i_refl=150, i_trans=700, n_steps=2500, pad_factor=2)
    a = two_run_rt(grid, pulse, eps_inf=dielectric_slab_eps(grid, 3.0, 3.7, 2.3), **where)
    b = two_run_rt(grid, pulse, regions=(MaterialRegion(300, 330, glass),), absorption_check=True, **where)
    out["slab"], out["dispersive slab"] = [a.r[::40], a.t[::40], a.inc_analytic[::40]], [b.r[::40], b.t[::40], b.a_vol[::40]]
    out["materials"] = [m.chi(2 * np.pi * f) for m in (gold, glass)] + [m.chi_discrete(2 * np.pi * f, 0.01) for m in (gold, glass)]
    out["formula"] = [*slab_rt(f, 0.33, 3.0 + 0.2j)]
    out["inverse"] = [slab_invert_eps(f, 0.21, *slab_rt(f, 0.21, 2.5 + 0.1j), np.full(7, 2.4 + 0j))]
    out["floquet"] = [np.array([hill_quasifrequency(4.0, lambda t: 2.0 + 0.4 * np.sin(5.0 * t), 2 * np.pi / 5.0, 2.8, 400)])]
    out["boundary"] = [mur1_reflection_exact(f, 0.02, 0.7)]
    t = 0.7 + 0.05 * np.arange(200)
    out["spectrum"] = [spectrum(t, np.exp(-((t - 4) ** 2)) * np.cos(8 * t), 2)[1][::20]]
    ring = Grid1D(600, 0.02, 0.9)
    s = Solver1D(ring, eps_inf=2.0, periodic=True, schedule=lambda sol, t: sol.eps_inf.__setitem__(slice(None), 3.0 if t > 2.0 else 2.0))
    seed_traveling_wave(s, np.exp(-((ring.z_e - 5) ** 2)) * np.sin(6 * ring.z_e))
    out["temporal step"] = [s.run(300, probes={"p": 400}).probes["p"][::25], s.h[::50]]
    return out


def interface() -> dict:
    from sim_agent.codes import run_fdtd, run_transfer_matrix
    from sim_agent.interface import Result, Stack, read_result, read_stack, write_result, write_stack

    rng, out = np.random.default_rng(7), {}
    stacks = [Stack((520.0, 640.0, 777.0), tuple((float(rng.uniform(40, 300)), float(rng.uniform(1.3, 3.0))) for _ in range(k)),
                    n_right=float(rng.uniform(1, 2))) for k in (1, 2, 3, 4)]
    out["fdtd"] = [np.array([r.R, r.T]) for r in map(run_fdtd, stacks)]
    inside = [Stack(s.wavelengths_nm, s.layers, 1.7, s.n_right) for s in stacks]
    out["transfer matrix"] = [np.array([r.R, r.T]) for r in map(run_transfer_matrix, stacks + inside)]
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "x.txt"
        write_stack(f, inside[1])
        words = f.read_text().split()
        out["file"] = [np.array([float(w) for w in words if w[0].isdigit()])]
        f.write_text("layered-stack 1\nwavelength_nm 500 600\nn_left 1.1\nn_right 1.2\nlayer 123 1.4\nlayer 45 2.2\nend\n")
        s = read_stack(f)
        out["read"] = [np.array([*s.wavelengths_nm, s.n_left, s.n_right, *s.layers[0], *s.layers[1]])]
        write_result(f, Result((500.0, 600.0), (0.1, 0.2), (0.9, 0.8)))
        good = read_result(f)
        f.write_text("stack-result 1\n500.0 0.1 0.9\n600.0 0.2")
        try:
            read_result(f)
            noticed = 0.0
        except Exception:  # noqa: BLE001
            noticed = 1.0
        out["result file"] = [np.array([good.R, good.T]), np.array([noticed])]
    return out


if __name__ == "__main__":
    numbers = {"solver": solver, "interface": interface}[sys.argv[1]]()
    flat = {k: np.concatenate([np.ravel(np.asarray(v, dtype=complex)) for v in vs]) for k, vs in numbers.items()}
    print(json.dumps({k: [v.real.tolist(), v.imag.tolist()] for k, v in flat.items()}))
