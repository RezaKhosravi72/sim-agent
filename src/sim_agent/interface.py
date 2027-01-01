"""The data interface between the simulation codes.

A code reads one small text file and writes one small text file. Both can be read by a person and by any language.
Units are part of the names, and "end" marks a complete file, so a file that was cut off is noticed.

    layered-stack 1                      stack-result 1
    wavelength_nm 600.0                  600.0 0.147929 0.852071      (wavelength_nm, R, T)
    n_left 1.0                           end
    n_right 1.0
    layer 100.0 1.5     (thickness_nm, refractive index)
    end
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


class InputError(ValueError):
    """The input makes no physical sense or a code cannot handle it. The message says how to correct it."""


@dataclass(frozen=True)
class Stack:
    """Flat layers, light at normal incidence from the left, no absorption."""

    wavelengths_nm: tuple[float, ...]
    layers: tuple[tuple[float, float], ...] = ()  # (thickness_nm, refractive index), in the order the light meets them
    n_left: float = 1.0
    n_right: float = 1.0

    def __post_init__(self) -> None:
        if not self.wavelengths_nm:
            raise InputError("give at least one wavelength in nm")
        for w in self.wavelengths_nm:
            if not (math.isfinite(w) and w > 0):
                raise InputError(f"wavelength_nm must be > 0, got {w}. Give the vacuum wavelength in nanometres, for example 600.")
        for d, n in self.layers:
            if not (math.isfinite(d) and d > 0):
                raise InputError(f"thickness_nm must be > 0, got {d}. Give the thickness in nanometres, for example 200.")
            _check_index("refractive_index", n)
        _check_index("n_left", self.n_left)
        _check_index("n_right", self.n_right)


@dataclass(frozen=True)
class Result:
    wavelengths_nm: tuple[float, ...]
    R: tuple[float, ...]  # reflected fraction of the power
    T: tuple[float, ...]  # transmitted fraction of the power


def _check_index(name: str, n: float) -> None:
    if not (math.isfinite(n) and 1.0 <= n <= 10.0):
        raise InputError(f"{name} must lie between 1 and 10, got {n}. If you have a relative permittivity, take its square root.")


def write_stack(path: Path, s: Stack) -> None:
    lines = ["layered-stack 1", "wavelength_nm " + " ".join(repr(float(w)) for w in s.wavelengths_nm),
             f"n_left {float(s.n_left)!r}", f"n_right {float(s.n_right)!r}"]
    lines += [f"layer {float(d)!r} {float(n)!r}" for d, n in s.layers]
    path.write_text("\n".join(lines + ["end"]) + "\n")


def read_stack(path: Path) -> Stack:
    head, *rows = _complete_lines(path, "layered-stack 1")
    one = {"n_left": 1.0, "n_right": 1.0}
    waves, layers = (), []
    for row in rows:
        key, *values = row.split()
        if key == "wavelength_nm":
            waves = tuple(map(float, values))
        elif key == "layer":
            layers.append((float(values[0]), float(values[1])))
        elif key in one:
            one[key] = float(values[0])
        else:
            raise InputError(f"unknown key {key!r} in {path.name}")
    return Stack(waves, tuple(layers), **one)


def write_result(path: Path, r: Result) -> None:
    rows = [f"{w!r} {a!r} {b!r}" for w, a, b in zip(r.wavelengths_nm, r.R, r.T)]
    path.write_text("\n".join(["stack-result 1", *rows, "end"]) + "\n")


def read_result(path: Path) -> Result:
    _, *rows = _complete_lines(path, "stack-result 1")
    table = [tuple(map(float, row.split())) for row in rows]
    return Result(*(tuple(col) for col in zip(*table)))


def _complete_lines(path: Path, header: str) -> list[str]:
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    if not lines or lines[0] != header:
        raise InputError(f"{path.name} does not start with {header!r}")
    if lines[-1] != "end":
        raise InputError(f"{path.name} is incomplete: the last line is not 'end'")
    return lines[:-1]
