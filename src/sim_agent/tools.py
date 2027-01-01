"""The tools of the question agent. The docstrings and type hints are what the model sees, here and in the MCP server."""
from __future__ import annotations

import time
from typing import Any, Literal

from .codes import run_fdtd as fdtd
from .codes import run_transfer_matrix as transfer_matrix
from .interface import InputError, Stack


def _stack(waves: list[float], thickness: list[float], index: list[float], repeat: int, n_left: float, n_right: float) -> Stack:
    if len(thickness) != len(index):
        raise InputError(f"layer_thickness_nm has {len(thickness)} values and layer_refractive_index has {len(index)}. Each layer needs one of both.")
    if not 1 <= repeat <= 100:
        raise InputError(f"repeat must lie between 1 and 100, got {repeat}")
    return Stack(tuple(waves), tuple(zip(thickness, index)) * repeat, n_left, n_right)


def run_fdtd(wavelength_nm: float, layer_thickness_nm: list[float], layer_refractive_index: list[float], repeat: int = 1,
             n_right: float = 1.0) -> dict[str, Any]:
    """Compute the reflected fraction R and the transmitted fraction T of the light power for flat layers, with the FDTD code
    (Maxwell's equations, step by step in time). Light comes from vacuum or air on the left, at normal incidence.
    The materials do not absorb, so R + T = 1. This code cannot compute oblique incidence, polarisation effects or absorption.

    Args:
        wavelength_nm: vacuum wavelength in nanometres.
        layer_thickness_nm: thickness of each layer in nanometres, in the order the light meets them. Empty for a single interface.
        layer_refractive_index: refractive index of each layer, in the same order.
        repeat: how often the whole list of layers is repeated, for example 8 for a mirror of 8 layer pairs.
        n_right: refractive index of the thick medium behind the layers, for example 1.5 for a glass substrate; 1 for air.
    """
    start = time.perf_counter()
    stack = _stack([wavelength_nm], layer_thickness_nm, layer_refractive_index, repeat, 1.0, n_right)
    fine, coarse = fdtd(stack), fdtd(stack, cells=30)
    error = abs(fine.R[0] - coarse.R[0]) / 3  # second-order method: halving the cell size divides the error by about 4
    return {"code": "fdtd", "R": round(fine.R[0], 6), "T": round(fine.T[0], 6), "R_plus_T": round(fine.R[0] + fine.T[0], 6),
            "estimated_grid_error_of_R": float(f"{error:.1e}"), "seconds": round(time.perf_counter() - start, 2)}


def run_transfer_matrix(wavelength_nm: float, layer_thickness_nm: list[float], layer_refractive_index: list[float], repeat: int = 1,
                        n_left: float = 1.0, n_right: float = 1.0) -> dict[str, Any]:
    """Compute R and T for flat layers with the transfer-matrix code. It is independent of the FDTD code, so use it to check
    an FDTD result. It also handles light that comes from inside a medium (n_left above 1). Normal incidence, no absorption.

    Args:
        wavelength_nm: vacuum wavelength in nanometres.
        layer_thickness_nm: thickness of each layer in nanometres, in the order the light meets them. Empty for a single interface.
        layer_refractive_index: refractive index of each layer, in the same order.
        repeat: how often the whole list of layers is repeated.
        n_left: refractive index of the medium the light comes from; 1 for air.
        n_right: refractive index of the thick medium behind the layers; 1 for air.
    """
    r = transfer_matrix(_stack([wavelength_nm], layer_thickness_nm, layer_refractive_index, repeat, n_left, n_right))
    return {"code": "transfer_matrix", "R": round(r.R[0], 6), "T": round(r.T[0], 6)}


def scan_wavelength(wavelength_min_nm: float, wavelength_max_nm: float, layer_thickness_nm: list[float],
                    layer_refractive_index: list[float], points: int = 21, repeat: int = 1, n_right: float = 1.0) -> dict[str, Any]:
    """Compute R at several equally spaced wavelengths with one FDTD run. Use it to find a minimum, a maximum or a band.
    To find a wavelength more precisely, call it again with a smaller range.

    Args:
        wavelength_min_nm: shortest vacuum wavelength in nanometres.
        wavelength_max_nm: longest vacuum wavelength in nanometres, at most 3 times the shortest one.
        layer_thickness_nm: thickness of each layer in nanometres, in the order the light meets them.
        layer_refractive_index: refractive index of each layer, in the same order.
        points: number of wavelengths, from 2 to 101.
        repeat: how often the whole list of layers is repeated.
        n_right: refractive index of the thick medium behind the layers; 1 for air.
    """
    if not 0 < wavelength_min_nm < wavelength_max_nm <= 3 * wavelength_min_nm:
        raise InputError("wavelength_min_nm must be > 0 and smaller than wavelength_max_nm, and the ratio of both at most 3")
    if not 2 <= points <= 101:
        raise InputError(f"points must lie between 2 and 101, got {points}")
    step = (wavelength_max_nm - wavelength_min_nm) / (points - 1)
    waves = [wavelength_min_nm + i * step for i in range(points)]
    r = fdtd(_stack(waves, layer_thickness_nm, layer_refractive_index, repeat, 1.0, n_right))
    rows = [[round(w, 2), round(v, 5)] for w, v in zip(waves, r.R)]
    return {"code": "fdtd", "wavelength_nm_and_R": rows, "smallest_R": min(rows, key=lambda x: x[1]), "largest_R": max(rows, key=lambda x: x[1])}


def submit_answer(can_be_computed: bool, explanation: str, value: float | None = None,
                  quantity: Literal["power_fraction", "length_nm", "other_number"] = "other_number") -> str:
    """Give the final answer. Call this exactly once, at the end.

    Args:
        can_be_computed: false if the codes cannot answer the question or if needed information is missing.
        explanation: one or two sentences: how the answer was obtained and checked, or what is missing.
        value: the final number. Leave it out if can_be_computed is false.
        quantity: what the number is. power_fraction: a part of the light power, between 0 and 1, never in per cent.
            length_nm: a wavelength or a thickness in nanometres. other_number: a ratio, a refractive index or a
            count, but never a part of the light power.
    """
    if can_be_computed and value is None:
        raise InputError("give a value, or set can_be_computed to false")
    if can_be_computed and quantity == "power_fraction" and not 0 <= value <= 1:
        raise InputError(f"a power_fraction lies between 0 and 1, got {value}. For 4 per cent give 0.04.")
    return "received"


SIMULATION_TOOLS = [run_fdtd, run_transfer_matrix, scan_wavelength]
