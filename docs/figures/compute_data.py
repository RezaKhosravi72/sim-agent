"""Run both simulation codes for the two figures that show physics. Writes simulation_data.npz next to this file.

Run:  PYTHONPATH=src python docs/figures/compute_data.py
"""
from pathlib import Path

import numpy as np

from sim_agent.codes import run_fdtd, run_transfer_matrix
from sim_agent.interface import Stack

# 1. a mirror: six pairs of quarter-wave layers for 550 nm, on glass
HIGH, LOW, CENTRE, PAIRS = 2.3, 1.45, 550.0, 6
pair = ((CENTRE / 4 / HIGH, HIGH), (CENTRE / 4 / LOW, LOW))
waves = np.linspace(400, 800, 401)
mirror = Stack(tuple(waves), pair * PAIRS, n_right=1.5)
line = run_transfer_matrix(mirror)
points = run_fdtd(Stack(tuple(waves[::10]), pair * PAIRS, n_right=1.5))

# 2. a glass film on finer and finer grids
film = Stack((600.0,), ((100.0, 1.5),))
cells = np.array([20, 24, 32, 40, 60, 120])  # the edges of the film lie on grid points
R = np.array([run_fdtd(film, int(c)).R[0] for c in cells])
exact = run_transfer_matrix(film).R[0]

np.savez(Path(__file__).with_name("simulation_data.npz"), waves=waves, mirror_matrix=line.R, waves_fdtd=waves[::10],
         mirror_fdtd=points.R, cells=cells, film_fdtd=R, film_exact=exact)
print("largest difference of the two codes for the mirror:", np.abs(np.array(points.R) - np.array(line.R)[::10]).max())
for c, r in zip(cells, R):
    print(f"{c:4d} cells per wavelength: R = {r:.6f}, error = {r - exact:+.2e}")
