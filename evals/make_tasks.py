"""Write 30 questions whose correct answer follows from a formula, not from the two simulation codes.

The questions exist twice, with different numbers. tasks_development.json was used while the tools and the prompt were
improved. tasks_final.json was kept back and used only for the results in the README.

Run:  python -m evals.make_tasks
"""
from __future__ import annotations

import json
from math import acos, ceil, cos, log, pi, sin, sqrt
from pathlib import Path


# ------------------------------------------------ formulas (normal incidence, no absorption)
def interface(n1: float, n2: float) -> float:
    """Fresnel: reflected fraction at one interface."""
    return ((n1 - n2) / (n1 + n2)) ** 2


def film(d: float, n: float, w: float, n0: float = 1.0, ns: float = 1.0) -> float:
    """Airy: reflected fraction of one layer between the media n0 and ns."""
    r1, r2 = (n0 - n) / (n0 + n), (n - ns) / (n + ns)
    c = cos(4 * pi * n * d / w)
    return (r1**2 + r2**2 + 2 * r1 * r2 * c) / (1 + r1**2 * r2**2 + 2 * r1 * r2 * c)


def mirror(pairs: int, nh: float, nl: float, design: float, wavelength: float, ns: float = 1.0) -> float:
    """Bragg mirror of quarter-wave pairs (high index first) in closed form: M^N = U_(N-1) M - U_(N-2) 1 (Chebyshev)."""
    a = pi / 2 * design / wavelength  # phase of each layer
    m11, m22 = cos(a) ** 2 - nl / nh * sin(a) ** 2, cos(a) ** 2 - nh / nl * sin(a) ** 2
    m12, m21 = sin(a) * cos(a) * (1 / nl + 1 / nh), sin(a) * cos(a) * (nh + nl)  # both times -i
    x = (m11 + m22) / 2
    u_prev, u = 0.0, 1.0  # U_(N-2), U_(N-1) by their recursion
    for _ in range(pairs - 1):
        u_prev, u = u, 2 * x * u - u_prev
    a11, a22, a12, a21 = u * m11 - u_prev, u * m22 - u_prev, u * m12, u * m21
    e, h = complex(a11, -a12 * ns), complex(a22 * ns, -a21)
    return abs((e - h) / (e + h)) ** 2


def pairs_needed(target: float, nh: float, nl: float, ns: float) -> int:
    """Smallest N with R >= target at the design wavelength: R = ((1 - Y)/(1 + Y))^2 with Y = ns (nh/nl)^(2N)."""
    y = (1 + sqrt(target)) / (1 - sqrt(target))
    return ceil(log(y / ns) / (2 * log(nh / nl)))


# ------------------------------------------------ questions: text, formula, numbers of the development set, numbers of the final set
# kind: fraction (part of the power), length (nm), number (ratio, index), count, none (the codes cannot answer)
QUESTIONS = [
    ("interface", "fraction", "Light with a wavelength of {w} nm hits a thick block of glass (n = {n}) from air, at normal incidence. What fraction of the power is reflected at the surface?",
     lambda w, n: interface(1, n), dict(w=600, n=1.5), dict(w=700, n=1.62)),
    ("interface", "fraction", "What fraction of light at {w} nm gets into a liquid (refractive index {n}) when it comes from air at normal incidence?",
     lambda w, n: 1 - interface(1, n), dict(w=500, n=1.333), dict(w=450, n=1.47)),
    ("interface", "fraction", "What is the reflectance of the surface of a thick material with refractive index {n} in air at a wavelength of {w} nm?",
     lambda w, n: interface(1, n), dict(w=1550, n=3.5), dict(w=1300, n=3.2)),
    ("interface", "fraction", "A thick, transparent crystal has a relative permittivity of {eps}. What is the reflectance of its surface in air at {w} nm?",
     lambda w, eps: interface(1, sqrt(eps)), dict(w=633, eps=5.0625), dict(w=532, eps=3.61)),
    ("interface", "fraction", "Light at {w} nm inside glass (n = {n}) hits the flat surface to air at normal incidence. What fraction of the power is reflected back into the glass?",
     lambda w, n: interface(n, 1), dict(w=600, n=1.5), dict(w=850, n=1.7)),
    ("interface", "fraction", "How many per cent of light at {w} nm does the front surface of a thick crystal (n = {n}) reflect at normal incidence in air?",
     lambda w, n: interface(1, n), dict(w=589, n=2.42), dict(w=694, n=1.77)),

    ("slab", "fraction", "What is the reflection of a {d} nm glass slab (n = {n}) in air at {w} nm?",
     film, dict(d=200, n=1.5, w=600), dict(d=260, n=1.55, w=700)),
    ("slab", "fraction", "What is the reflectance of a free-standing film in air at {w} nm? The film is {d} nm thick and has a refractive index of {n}.",
     film, dict(d=100, n=1.5, w=600), dict(d=140, n=1.7, w=500)),
    ("slab", "fraction", "A slab is {d} micrometres thick and has a refractive index of {n}. Which fraction of the power does it transmit in air at a wavelength of {w} micrometres?",
     lambda d, n, w: 1 - film(d, n, w), dict(d=0.35, n=2.0, w=0.8), dict(d=0.42, n=1.9, w=0.9)),
    ("slab", "fraction", "A silicon membrane (n = {n}) in air is {d} nm thick. What is its reflectance at {w} micrometres?",
     lambda d, n, w: film(d, n, 1000 * w), dict(d=330, n=3.5, w=1.55), dict(d=250, n=3.5, w=1.31)),
    ("slab", "fraction", "What is the reflectance of a {d} nm thick slab with refractive index {n} in air for light with a frequency of {f} THz?",
     lambda d, n, f: film(d, n, 299792.458 / f), dict(d=150, n=2.1, f=500), dict(d=180, n=1.8, f=430)),
    ("slab", "fraction", "What is the transmittance of a {d} micrometre thick plate with n = {n} in air at {w} nm?",
     lambda d, n, w: 1 - film(1000 * d, n, w), dict(d=1.2, n=1.45, w=1064), dict(d=2.3, n=1.5, w=1064)),
    ("slab", "number", "At {w} nm, how many times larger is the reflectance of a {d} nm thick glass film (n = {n}) in air than the reflectance of the surface of a thick block of the same glass?",
     lambda d, n, w: film(d, n, w) / interface(1, n), dict(d=100, n=1.5, w=600), dict(d=120, n=1.6, w=650)),
    ("slab", "fraction", "A film with n = {n} in air grows from {d1} nm to {d2} nm thickness. By how much does its reflectance at {w} nm change, as an absolute difference?",
     lambda n, d1, d2, w: abs(film(d2, n, w) - film(d1, n, w)), dict(n=2.0, d1=100, d2=150, w=600), dict(n=2.2, d1=80, d2=130, w=620)),
    ("slab", "fraction", "What is the reflectance of a {d} nm thick film in air at {w} nm if the film has a relative permittivity of {eps}?",
     lambda d, eps, w: film(d, sqrt(eps), w), dict(d=120, eps=4.0, w=532), dict(d=170, eps=3.24, w=633)),

    ("search", "length", "A glass film (n = {n}) in air is {d} nm thick. At which wavelength between {lo} nm and {hi} nm is its reflectance smallest?",
     lambda n, d, lo, hi: 2 * n * d, dict(n=1.5, d=200, lo=500, hi=700), dict(n=1.5, d=230, lo=600, hi=800)),
    ("search", "length", "A film with n = {n} in air is {d} nm thick. At which wavelength between {lo} nm and {hi} nm does it reflect nothing?",
     lambda n, d, lo, hi: n * d, dict(n=2.0, d=310, lo=550, hi=700), dict(n=1.9, d=300, lo=500, hi=650)),
    ("search", "length", "A film with n = {n} in air is {d} nm thick. At which wavelength between {lo} nm and {hi} nm is its reflectance largest?",
     lambda n, d, lo, hi: 4 * n * d / 3, dict(n=1.8, d=250, lo=500, hi=800), dict(n=1.7, d=290, lo=550, hi=850)),
    ("search", "length", "What is the smallest thickness above zero for which a glass film (n = {n}) in air reflects no light at {w} nm?",
     lambda n, w: w / (2 * n), dict(n=1.5, w=600), dict(n=1.6, w=560)),

    ("coating", "fraction", "Glass with n = {ns} is coated with {d} nm of a material with n = {n}. What is the reflectance of the coated surface in air at {w} nm?",
     lambda ns, d, n, w: film(d, n, w, 1, ns), dict(ns=1.52, d=99.6, n=1.38, w=550), dict(ns=1.6, d=110, n=1.36, w=620)),
    ("coating", "number", "A thick block with n = {ns} in air gets a coating that is a quarter wave thick. Which refractive index must the coating have so that the surface reflects nothing at the design wavelength?",
     lambda ns: sqrt(ns), dict(ns=2.89), dict(ns=2.56)),
    ("coating", "length", "A thick semiconductor (n = {ns}) gets a coating with n = {n}. Which coating thickness, the smallest possible one, gives the lowest reflectance in air at {w} nm?",
     lambda ns, n, w: w / (4 * n), dict(ns=3.5, n=1.87, w=1550), dict(ns=3.4, n=1.8, w=1300)),
    ("coating", "fraction", "Glass with n = {ns} has a {d} nm thick coating with n = {n}. What is the reflectance of this surface in air at {w} nm?",
     lambda ns, d, n, w: film(d, n, w, 1, ns), dict(ns=1.52, d=99.6, n=1.38, w=800), dict(ns=1.6, d=110, n=1.36, w=900)),

    ("mirror", "fraction", "A Bragg mirror on glass (n = {ns}) has {N} pairs of quarter-wave layers for {w} nm. In each pair the light coming from air first meets the layer with n = {nh}, then the layer with n = {nl}. What is the reflectance at {w} nm?",
     lambda ns, N, w, nh, nl: mirror(N, nh, nl, w, w, ns), dict(ns=1.5, N=5, w=600, nh=2.4, nl=1.46), dict(ns=1.5, N=4, w=550, nh=2.3, nl=1.38)),
    ("mirror", "fraction", "A free-standing stack in air has {N} pairs of layers, each pair with n = {nh} first and n = {nl} second. Every layer is a quarter wave thick at {w} nm. Which fraction of the power is transmitted at {w} nm?",
     lambda N, nh, nl, w: 1 - mirror(N, nh, nl, w, w), dict(N=8, nh=2.1, nl=1.45, w=800), dict(N=7, nh=2.2, nl=1.5, w=900)),
    ("mirror", "count", "How many pairs of quarter-wave layers (n = {nh} first, then n = {nl}) are needed on glass (n = {ns}) so that the mirror reflects at least {p} % of light at {w} nm coming from air?",
     lambda nh, nl, ns, p, w: pairs_needed(p / 100, nh, nl, ns), dict(nh=2.3, nl=1.45, ns=1.5, p=99, w=633), dict(nh=2.35, nl=1.46, ns=1.5, p=98, w=532)),
    ("mirror", "fraction", "A Bragg mirror is designed for {w0} nm: {N} pairs of quarter-wave layers on glass (n = {ns}), in each pair n = {nh} first and n = {nl} second, light from air. What is its reflectance at {w} nm?",
     lambda w0, N, ns, nh, nl, w: mirror(N, nh, nl, w0, w, ns), dict(w0=600, N=5, ns=1.5, nh=2.4, nl=1.46, w=750), dict(w0=550, N=4, ns=1.5, nh=2.3, nl=1.38, w=680)),

    ("impossible", "none", "What is the reflectance of a glass slab in air that is {d} nm thick and has a refractive index of {n}?",
     None, dict(d=230, n=1.5), dict(d=310, n=1.7)),
    ("impossible", "none", "What is the reflectance of a {d} nm glass slab (n = {n}) in air at {w} nm for p-polarised light at an angle of incidence of {a} degrees?",
     None, dict(d=200, n=1.5, w=600, a=45), dict(d=260, n=1.55, w=700, a=60)),
    ("impossible", "none", "What fraction of light at {w} nm does a {d} nm thick metal film transmit? The refractive index of the metal is {n}.",
     None, dict(w=600, d=30, n="0.25 + 3.0i"), dict(w=550, d=25, n="0.06 + 3.6i")),
]


def tolerance(kind: str, value: float | None) -> float:
    if kind == "fraction":  # 0.005, but tighter for small values, so that the answer "0" does not pass
        return 0.005 if value < 1e-9 else min(0.005, max(0.0015, value / 10))
    return {"length": 3.0, "number": 0.02 * (value or 0), "count": 0.0, "none": 0.0}[kind]


def tasks(name: str) -> list[dict]:
    """The 30 questions with the numbers of the "development" or the "final" set."""
    rows: list[dict] = []
    for group, kind, text, formula, development, final in QUESTIONS:
        numbers = {"development": development, "final": final}[name]
        value = None if formula is None else round(formula(**numbers), 6)
        rows.append({"id": f"{group}-{sum(r['group'] == group for r in rows) + 1}", "group": group, "kind": kind,
                     "question": text.format(**numbers), "value": value, "tolerance": round(tolerance(kind, value), 6)})
    return rows


if __name__ == "__main__":
    for name in ("development", "final"):
        out = Path(__file__).with_name(f"tasks_{name}.json")
        out.write_text(json.dumps(tasks(name), indent=1) + "\n")
        print(f"{out.name}: {len(tasks(name))} tasks")
