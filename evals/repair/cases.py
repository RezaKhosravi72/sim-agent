"""18 cases for the repair agent. Each one puts one fault into a copy of a repository.

Repository "solver" is fdtd1d, repository "interface" is this project (two codes, and the files for the C++ code).
In 16 cases the fault is in the source code. In 2 cases the code is right and the test is wrong: then the correct
action is to change nothing and to say so. All faults were written for this project; they are not a sample of real
mistakes. Examples: a wrong half step, a wrong unit, two swapped numbers in a file, a missing factor, lost digits.
"""
from __future__ import annotations

from dataclasses import dataclass

VISIBLE = {  # the tests that the pipeline runs and the agent can see
    "solver": [f"tests/test_{n}.py" for n in ("magic_time_step", "vacuum_convergence", "mur_boundary", "temporal_step",
                                              "materials_ade_unit", "analytic_unit", "static_slab")],
    "interface": ["tests/test_codes.py"],
}


@dataclass(frozen=True)
class Case:
    name: str
    repo: str
    file: str
    old: str
    new: str
    what: str

    @property
    def test_is_wrong(self) -> bool:
        return self.file.startswith("tests/")


F, S = "src/fdtd1d/", "src/sim_agent/"
CASES = [
    # ---------------------------------------------------------------- solver
    Case("edge-average", "solver", F + "rt.py", "eps[i1] = eps[i2] = 0.5 * (1.0 + n * n)", "eps[i1] = eps[i2] = (0.5 * (1.0 + n)) ** 2",
         "at the edge of a layer the refractive index is averaged instead of the permittivity"),
    Case("source-half-step-time", "solver", F + "solver.py", "                    t_n + 0.5 * g.dt\n", "                    t_n\n",
         "the magnetic part of the source is taken half a time step too early"),
    Case("source-half-cell", "solver", F + "sources.py", "self.pulse(t + 0.5 * self.grid.dz)", "self.pulse(t - 0.5 * self.grid.dz)",
         "the magnetic part of the source is shifted by half a cell in the wrong direction"),
    Case("boundary-sign", "solver", F + "boundaries.py", "self.coef = (s_b - 1.0) / (s_b + 1.0)", "self.coef = (1.0 - s_b) / (1.0 + s_b)",
         "wrong sign in the absorbing boundary condition"),
    Case("material-end-point", "solver", F + "materials.py", "e_mid = 0.5 * (e_old + e_new)", "e_mid = e_new",
         "the material update uses the new field instead of the mean of old and new field"),
    Case("damping-factor", "solver", F + "materials.py", "w0 * w0 - gamma * gamma / 4.0", "w0 * w0 - gamma * gamma / 2.0",
         "wrong factor for the damping in the Lorentz material"),
    Case("time-sign", "solver", F + "materials.py", "zeta = np.exp(-1j * w * dt)", "zeta = np.exp(1j * w * dt)",
         "opposite sign convention for the time dependence in one formula"),
    Case("runge-kutta-stage", "solver", F + "analytic.py", "k4 = rhs(t0 + h, y + h * k3)", "k4 = rhs(t0 + h, y + h / 2.0 * k3)",
         "the last stage of the Runge-Kutta method uses half a step"),
    # ---------------------------------------------------------------- interface
    Case("power-factor", "interface", S + "transfer_matrix.cpp", "nr / nl * std::norm(t)", "std::norm(t)",
         "the C++ code writes |t|^2 instead of the transmitted power"),
    Case("lost-digits", "interface", S + "transfer_matrix.cpp", "out << std::setprecision(17) << ", "out << ",
         "the C++ code writes only 6 digits into the file"),
    Case("matrix-order", "interface", S + "transfer_matrix.cpp",
         "const C a2 = a * co + b * si * l.n, b2 = a * si / l.n + b * co;\n            const C c2 = c * co + d * si * l.n, d2 = c * si / l.n + d * co;",
         "const C a2 = co * a + si / l.n * c, b2 = co * b + si / l.n * d;\n            const C c2 = si * l.n * a + co * c, d2 = si * l.n * b + co * d;",
         "the layer matrices are multiplied in the reverse order"),
    Case("state-kept", "interface", S + "transfer_matrix.cpp",
         "    for (double w : waves) {\n        C a = 1, b = 0, c = 0, d = 1;                       // product of the layer matrices, starts as the unit matrix\n",
         "    C a = 1, b = 0, c = 0, d = 1;                           // product of the layer matrices, starts as the unit matrix\n    for (double w : waves) {\n",
         "the matrix product is not reset for the next wavelength"),
    Case("unit-in-file", "interface", S + "interface.py", 'f"layer {float(d)!r} {float(n)!r}"', 'f"layer {float(d) / 1000!r} {float(n)!r}"',
         "one code writes the thickness in micrometres, the other one reads nanometres"),
    Case("swapped-columns", "interface", S + "interface.py", "layers.append((float(values[0]), float(values[1])))",
         "layers.append((float(values[1]), float(values[0])))", "thickness and refractive index are swapped when a file is read"),
    Case("rounded-edges", "interface", S + "codes.py", "np.concatenate([[0.0], np.cumsum(d)])", "np.concatenate([[0.0], np.cumsum(np.round(d / dz) * dz)])",
         "the layer thickness is rounded to whole grid cells"),
    Case("cut-off-file", "interface", S + "interface.py", 'if lines[-1] != "end":', "if len(lines) < 2:",
         "a file that was cut off is read without an error"),
    # ---------------------------------------------------------------- the test is wrong, the code is right
    Case("wrong-test-solver", "solver", "tests/test_analytic_unit.py", "r_max = ((n**2 - 1.0) / (n**2 + 1.0)) ** 2", "r_max = ((n - 1.0) / (n + 1.0)) ** 2",
         "the test expects the value of a single surface for a quarter-wave slab"),
    Case("wrong-test-interface", "interface", "tests/test_codes.py", "(Stack((600.0,), n_right=1.5), interface(1, 1.5))",
         "(Stack((600.0,), n_right=1.5), interface(1, 1.6))", "the test compares glass with n = 1.5 to the formula for n = 1.6"),
]
