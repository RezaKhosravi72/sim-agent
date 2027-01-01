"""Draw all figures of the README and of docs/. No model and no simulation is needed.

Needs matplotlib. The charts read the stored runs in results/ and simulation_data.npz (from compute_data.py). The few numbers in the schematics are typed in.

Run from the project folder:  python docs/figures/make_figures.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from drawing import (AGENT, ALONE, CPP, FAULT, FILES, INK, LINE, PYTHON, SOFT, arrow, canvas, card, lock, mark, note, page, panel,  # noqa: E402
                     person, plt, wave)
from evals.report import interval, load  # noqa: E402

RESULTS, DATA = HERE.parents[1] / "results", np.load(HERE / "simulation_data.npz")
MODELS = {"gpt-oss-20b": "gpt-oss-20b", "qwen4-35b": "Qwen4-35B"}


def save(f, name):
    f.savefig(HERE / f"{name}.png", facecolor="white")
    plt.close(f)


def correct(r):
    return r["correct"]


# ================================================================ schematics
def overview():
    f, ax = canvas(6.5)
    panel(ax, 4.55, 0.25, 3.5, 6.0, "two simulation codes")
    card(ax, 4.95, 4.0, 2.7, 1.45, "Python code", "time steps on a grid", PYTHON)
    card(ax, 4.95, 0.65, 2.7, 1.45, "C++ code", "one matrix per layer", CPP)
    page(ax, 5.15, 2.3, 0.62, 0.8)
    note(ax, 6.0, 2.7, "called through\ntext files", ha="left")
    # left: questions
    card(ax, 0.3, 5.0, 3.0, 1.25, "a question", "How much is reflected?")
    card(ax, 0.3, 2.62, 3.0, 1.35, "question agent", "can run both codes", AGENT)
    card(ax, 0.3, 0.3, 3.0, 1.25, "a number", "R = 0.148")
    arrow(ax, (1.8, 4.9), (1.8, 4.05)), arrow(ax, (1.8, 2.5), (1.8, 1.65)), arrow(ax, (3.42, 3.25), (4.45, 3.25), AGENT, both=True)
    # right: repairs
    card(ax, 9.3, 5.0, 3.0, 1.25, "a failed test", "the code has a fault", FAULT)
    card(ax, 9.3, 2.62, 3.0, 1.35, "repair agent", "looks for the fault", AGENT)
    card(ax, 9.3, 0.3, 3.0, 1.25, "a patch", "a person decides")
    arrow(ax, (10.8, 4.9), (10.8, 4.05)), arrow(ax, (10.8, 2.5), (10.8, 1.65)), arrow(ax, (9.18, 3.25), (8.15, 3.25), AGENT, both=True)
    save(f, "overview")


def physics():
    light = "#3F6C9B"
    f = plt.figure(figsize=(6.3, 2.5))
    ax = f.add_axes([0, 0, 0.47, 1])
    ax.set(xlim=(0, 5.92), ylim=(0, 5))
    ax.axis("off")
    ax.add_patch(plt.Rectangle((3.85, 0.75), 1.95, 3.3, fc="#EEF3F8", ec="none", zorder=2))
    for i in range(12):
        ax.add_patch(plt.Rectangle((2.35 + 0.125 * i, 0.75), 0.125, 3.3, fc=(PYTHON, "#A9BFD6")[i % 2], ec="none", zorder=3))
    note(ax, 3.1, 4.4, "12 thin layers", INK), note(ax, 4.85, 4.4, "glass", INK)
    wave(ax, 0.1, 2.2, 3.1, 0.3, light), wave(ax, 2.2, 0.1, 1.6, 0.25, light), wave(ax, 3.95, 5.7, 2.35, 0.16, light)
    note(ax, 1.12, 3.75, "light comes in"), note(ax, 1.12, 0.98, "reflected: R"), note(ax, 4.85, 2.88, "transmitted: T")
    note(ax, 3.1, 0.32, "R + T = 1", INK, weight="bold", size=9.2)
    b = f.add_axes([0.575, 0.2, 0.41, 0.66])
    b.plot(DATA["waves"], 100 * DATA["mirror_matrix"], color=CPP, lw=2, label="C++ code")
    b.plot(DATA["waves_fdtd"], 100 * DATA["mirror_fdtd"], "o", color=PYTHON, ms=4.6, mec="white", mew=0.7, label="Python code")
    b.set(xlabel="wavelength (nm)", ylim=(0, 105), xlim=(395, 805), yticks=[0, 50, 100], yticklabels=["0", "50", "100 %"])
    b.set_title("reflected light", fontsize=9, loc="left", color=INK, pad=7)
    b.grid(axis="y"), b.legend(frameon=False, fontsize=8.6, loc="center", bbox_to_anchor=(0.42, 0.34), handlelength=1.3)
    save(f, "physics")


def file_format():
    f, ax = canvas(5.0)
    card(ax, 0.25, 2.95, 2.75, 1.55, "Python program", "writes this file,\nreads the result", FILES)
    card(ax, 0.25, 0.55, 2.75, 1.55, "C++ code", "reads this file,\nwrites the result", CPP)
    arrow(ax, (3.13, 3.6), (4.05, 3.15)), arrow(ax, (4.05, 1.85), (3.13, 1.4))
    lines = ["layered-stack 1", "wavelength_nm 600.0", "n_left 1.0", "n_right 1.0", "layer 100.0 1.5", "end"]
    page(ax, 4.2, 0.35, 4.0, 4.3, lines, size=8.8)
    step = 3.8 / 6
    for i, text in {0: "name and version", 1: "the unit is in the name", 4: "thickness, refractive index", 5: "the file is complete"}.items():
        y = 4.3 - (i + 0.5) * step
        ax.plot([4.5 + 0.147 * len(lines[i]) + 0.12, 8.75], [y, y], color=AGENT, lw=1, zorder=7)
        ax.plot([8.75], [y], "o", color=AGENT, ms=4.5, zorder=8)
        note(ax, 8.98, y, text, INK, ha="left", size=9)
    save(f, "file_format")


def agent_loop():
    f, ax = canvas(4.6)
    card(ax, 0.2, 1.55, 2.0, 1.5, "question", "in plain words")
    card(ax, 3.2, 1.55, 2.6, 1.5, "language model", "chooses the\nnext step", AGENT)
    card(ax, 8.9, 1.55, 3.4, 1.5, "program", "runs the simulation\ncode as a tool")
    arrow(ax, (2.3, 2.3), (3.1, 2.3))
    arrow(ax, (5.9, 2.72), (8.8, 2.72), AGENT), arrow(ax, (8.8, 1.9), (5.9, 1.9))
    note(ax, 7.35, 3.3, "run the code with\n600 nm, 100 nm, n = 1.5", AGENT), note(ax, 7.35, 1.45, "R = 0.148, T = 0.852", FILES)
    note(ax, 7.35, 4.2, "repeat until the model has the answer", INK, size=9.4, weight="bold")
    arrow(ax, (4.5, 1.42), (4.5, 0.62)), note(ax, 4.5, 0.33, "answer: R = 0.148", INK, size=9.4, weight="bold")
    save(f, "agent_loop")


def pipeline():
    f, ax = canvas(8.3)
    panel(ax, 0.1, 5.55, 12.4, 2.6, "GitHub pipeline"), panel(ax, 0.1, 0.1, 12.4, 5.25, "GitLab pipeline")
    steps = (("build", "compile the\nC++ code", FILES), ("test", "43 tests", FILES), ("speed", "measure and store", FILES),
             ("image", "build it, start\nthe web service", FILES))
    for x, step in zip((0.4, 3.5, 6.6, 9.7), steps):
        card(ax, x, 5.8, 2.5, 1.55, *step)
    for x in (2.98, 6.08, 9.18):
        arrow(ax, (x, 6.5), (x + 0.44, 6.5))
    for x, step in zip((3.5, 6.6), steps[1:3]):
        card(ax, x, 3.0, 2.5, 1.55, *step)
    arrow(ax, (6.08, 3.7), (6.52, 3.7))
    arrow(ax, (4.75, 2.87), (4.75, 2.12), FAULT), note(ax, 4.95, 2.52, "a test fails", FAULT, ha="left", size=9)
    card(ax, 3.5, 0.42, 2.5, 1.6, "repair agent", "looks for\nthe fault", AGENT), note(ax, 1.9, 1.2, "runs only if a\nmodel server is set")
    arrow(ax, (6.1, 1.2), (7.3, 1.2)), page(ax, 7.45, 0.75, 0.85, 1.1), note(ax, 7.87, 0.42, "patch file")
    arrow(ax, (8.45, 1.2), (9.65, 1.2)), person(ax, 10.5, 1.2, 1.15), note(ax, 10.5, 0.45, "a person decides", INK, size=9)
    save(f, "pipeline")


def repair_agent():
    f, ax = canvas(4.3)
    panel(ax, 0.2, 0.2, 8.1, 3.95, "a copy of the project")
    steps = (("read", "test output\nand code", AGENT), ("change", "one place in\nthe code", AGENT), ("test", "run the tests\nagain", AGENT))
    for x, step in zip((0.5, 3.15, 5.8), steps):
        card(ax, x, 1.75, 2.15, 1.5, *step)
    arrow(ax, (2.7, 2.45), (3.1, 2.45), AGENT), arrow(ax, (5.35, 2.45), (5.75, 2.45), AGENT)
    arrow(ax, (6.88, 1.63), (1.58, 1.63), AGENT, bend=-0.13), note(ax, 4.23, 0.6, "repeat while a test fails", AGENT, size=9)
    arrow(ax, (8.4, 2.2), (9.1, 2.2)), page(ax, 9.22, 1.65, 0.85, 1.1), note(ax, 9.65, 1.3, "patch file")
    arrow(ax, (10.2, 2.2), (10.9, 2.2)), person(ax, 11.6, 2.15, 1.15), note(ax, 11.6, 1.3, "a person\ndecides")
    lock(ax, 8.85, 3.72, 0.9), note(ax, 9.2, 3.7, "Its tools cannot change\nthe tests or the original.", FAULT, ha="left", size=8.8)
    save(f, "repair_agent")


def judge():
    f, ax = canvas(4.5)
    card(ax, 0.2, 2.45, 2.3, 1.55, "repaired code", "from the agent", AGENT)
    card(ax, 3.55, 2.45, 3.0, 1.55, "check 1", "Do all tests pass?")
    card(ax, 7.6, 2.45, 3.0, 1.55, "check 2", "Are the hidden\nnumbers right?")
    arrow(ax, (2.6, 3.2), (3.45, 3.2)), arrow(ax, (6.65, 3.2), (7.5, 3.2)), arrow(ax, (10.7, 3.2), (11.4, 3.2))
    note(ax, 7.07, 3.5, "yes"), note(ax, 11.05, 3.5, "yes")
    mark(ax, 11.85, 3.2, True, 0.36), note(ax, 11.85, 2.55, "correct", INK, size=9.4, weight="bold")
    for x, text in ((5.05, "the tests still fail"), (9.1, "wrong, but all tests pass")):
        arrow(ax, (x, 2.33), (x, 1.4), FAULT), note(ax, x + 0.18, 1.9, "no", FAULT, ha="left")
        mark(ax, x, 1.0, False, 0.3), note(ax, x, 0.4, text, INK, size=9.4, weight="bold")
    save(f, "judge")


def wrong_repair():
    f, ax = canvas(6.1)
    for x0, title, repaired in ((0.2, "before: the Python code has a fault", False), (6.5, "after the wrong repair", True)):
        panel(ax, x0, 0.2, 5.9, 5.75, title, INK)
        card(ax, x0 + 0.3, 3.4, 2.3, 1.55, "Python code", "calls the\nC++ code" if repaired else "rounds the\nthickness", PYTHON)
        card(ax, x0 + 3.3, 3.4, 2.3, 1.55, "C++ code", "computes", CPP)
        if repaired:
            arrow(ax, (x0 + 2.66, 4.05), (x0 + 3.24, 4.05), FAULT, lw=2.6)
        for x in (x0 + 1.45, x0 + 4.45):
            arrow(ax, (x, 3.28), (x, 2.55))
        note(ax, x0 + 1.45, 2.27, "number", CPP if repaired else PYTHON, size=9.2, weight="bold")
        note(ax, x0 + 4.45, 2.27, "number", CPP, size=9.2, weight="bold")
        note(ax, x0 + 2.95, 2.27, "=" if repaired else "≠", INK, size=15, weight="bold")
        mark(ax, x0 + 1.15, 1.5, repaired, 0.25)
        note(ax, x0 + 1.55, 1.5, "all tests pass" if repaired else "a test fails", INK, size=9.4, weight="bold", ha="left")
        if repaired:
            mark(ax, x0 + 1.15, 0.8, False, 0.25), note(ax, x0 + 1.55, 0.8, "hidden numbers do not match", INK, size=9.4, weight="bold", ha="left")
    save(f, "wrong_repair")


def same_wrong_input():
    f, ax = canvas(4.3)
    card(ax, 0.2, 1.3, 2.9, 1.75, "agent", "225 nm for each layer\n(should be 102 and 150)", FAULT, size=8.2)
    card(ax, 4.3, 2.4, 2.5, 1.45, "Python code", "T = 0.999", PYTHON)
    card(ax, 4.3, 0.45, 2.5, 1.45, "C++ code", "T = 0.999", CPP)
    arrow(ax, (3.2, 2.45), (4.2, 3.05)), arrow(ax, (3.2, 1.85), (4.2, 1.25))
    arrow(ax, (6.9, 3.05), (7.95, 2.55)), arrow(ax, (6.9, 1.25), (7.95, 1.75))
    mark(ax, 8.45, 2.55, True, 0.27), note(ax, 8.88, 2.55, "both codes agree", INK, ha="left", size=9.4, weight="bold")
    mark(ax, 8.45, 1.75, False, 0.27), note(ax, 8.88, 1.75, "correct is T = 0.019", INK, ha="left", size=9.4, weight="bold")
    save(f, "same_wrong_input")


def tool_input():
    f, ax = canvas(3.9)
    first = ["layers: [", "  {thickness_nm: 100,", "   refractive_index: 1.5},", "  {thickness_nm: 80,", "   refractive_index: 2.1}]"]
    new = ["layer_thickness_nm:", "    [100, 80]", "layer_refractive_index:", "    [1.5, 2.1]"]
    note(ax, 2.85, 3.6, "first version: a list of records", INK, size=9.4, weight="bold"), page(ax, 0.2, 0.2, 5.3, 3.05, first, size=8.6, color=FAULT)
    note(ax, 9.75, 3.6, "new version: two plain lists", INK, size=9.4, weight="bold"), page(ax, 7.1, 0.2, 5.3, 3.05, new, size=8.6, color=AGENT)
    arrow(ax, (5.75, 1.7), (6.85, 1.7), lw=2.6)
    save(f, "tool_input")


# ================================================================ charts
def results_chart():
    """The main results in one figure: the questions on the left, the repairs on the right."""
    f, (left, right) = plt.subplots(1, 2, figsize=(6.3, 2.45), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})

    def bar(ax, y, height, rows, task, ok, color):
        rate, low, high = interval(rows, task, ok)
        ax.barh(y, rate, height, color=color, zorder=2)
        ax.plot([low, high], [y, y], color="white", lw=4.2, zorder=3, solid_capstyle="round")
        ax.plot([low, high], [y, y], color=INK, lw=1.7, zorder=4, solid_capstyle="round")
        ax.text(3, y, f"{sum(map(ok, rows))} of {len(rows)}", va="center", fontsize=8.8, weight="bold", zorder=5, color="white" if color == AGENT else INK)

    for i, folder in enumerate(("qwen4-35b", "gpt-oss-20b")):
        runs = RESULTS / "final" / folder
        bar(left, 1.15 * i - 0.21, 0.36, load(runs / "questions.jsonl"), "id", correct, AGENT)
        bar(left, 1.15 * i + 0.21, 0.36, load(runs / "questions_no_tools.jsonl"), "id", correct, ALONE)
        bar(right, 1.15 * i, 0.36, load(runs / "repairs.jsonl"), "case", lambda r: r["result"] == "correct", AGENT)
    for ax, title in ((left, "Questions: correct answers"), (right, "Repairs: correct runs")):
        ax.set(xlim=(0, 100.5), ylim=(1.62, -0.5), xticks=[0, 50, 100], xticklabels=["0", "50", "100 %"])
        ax.set_title(title, loc="left", fontsize=9.4, weight="bold", color=INK, pad=6)
        ax.spines["left"].set_visible(False), ax.grid(axis="x")
    left.set_yticks([0, 1.15], ["Qwen4-35B", "gpt-oss-20b"], fontsize=9.4, color=INK, weight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=AGENT), plt.Rectangle((0, 0), 1, 1, color=ALONE), plt.Line2D([], [], color=INK, lw=1.4)]
    f.legend(handles, ["agent", "model alone, without the codes", "95 % interval"], frameon=False, ncol=3, loc="lower center", fontsize=8.6,
             handlelength=1.2, columnspacing=1.8)
    f.tight_layout(pad=0.4, w_pad=2.2, rect=(0, 0.1, 1, 1))
    save(f, "results")


def questions_chart():
    f, ax = plt.subplots(figsize=(6.3, 2.5))
    y, ticks = 0.0, []
    for folder, name in MODELS.items():
        ticks.append((y + 0.21, name))
        for file, color, dy in (("questions.jsonl", AGENT, 0), ("questions_no_tools.jsonl", ALONE, 0.42)):
            rows = load(RESULTS / "final" / folder / file)
            rate, low, high = interval(rows, "id", correct)
            ax.barh(y + dy, rate, 0.36, color=color, zorder=2)
            ax.plot([low, high], [y + dy] * 2, color="white", lw=4.2, zorder=3, solid_capstyle="round")
            ax.plot([low, high], [y + dy] * 2, color=INK, lw=1.7, zorder=4, solid_capstyle="round")
            ax.text(2, y + dy, f"{sum(map(correct, rows))} of {len(rows)}", va="center", fontsize=8.8, weight="bold", zorder=5,
                    color="white" if color == AGENT else INK)
        y += 1.25
    ax.set(xlim=(0, 100.5), xticks=[0, 25, 50, 75, 100], xticklabels=["0", "25", "50", "75", "100 %"], ylim=(y - 0.55, -0.32))
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=9.6, color=INK, weight="bold")
    ax.spines["left"].set_visible(False), ax.grid(axis="x"), ax.set_xlabel("correct answers")
    handles = [plt.Rectangle((0, 0), 1, 1, color=AGENT), plt.Rectangle((0, 0), 1, 1, color=ALONE), plt.Line2D([], [], color=INK, lw=1.4)]
    f.legend(handles, ["with the simulation codes", "model alone", "95 % interval"], frameon=False, ncol=3, loc="upper center", fontsize=8.6,
             handlelength=1.2, columnspacing=1.8)
    f.tight_layout(pad=0.4, rect=(0, 0, 1, 0.9))
    save(f, "questions")


def repairs_chart():
    good = {}
    for folder in MODELS:
        good[folder] = defaultdict(list)
        for r in load(RESULTS / "final" / folder / "repairs.jsonl"):
            good[folder][r["case"]].append(r["result"] == "correct")
    small, large = good.values()
    cases = sorted(small, key=lambda c: (-sum(small[c]), -sum(large[c])))
    f, ax = canvas(5.0)
    x0, empty = 3.5, "#DDE1E8"
    for (folder, name), y0 in zip(MODELS.items(), (2.6, 0.7)):
        runs = [ok for v in good[folder].values() for ok in v]
        note(ax, 0.2, y0 + 1.0, name, INK, ha="left", size=10, weight="bold")
        note(ax, 0.2, y0 + 0.48, f"{sum(runs)} of {len(runs)} correct", INK, ha="left", size=9.4)
        for i, c in enumerate(cases):
            for j, ok in enumerate(sorted(good[folder][c], reverse=True)):
                ax.add_patch(FancyBboxPatch((x0 + 0.5 * i, y0 + 0.5 * (2 - j)), 0.42, 0.42, lw=0, boxstyle="round,pad=0,rounding_size=0.07",
                                            fc=AGENT if ok else empty))
    note(ax, x0 + 4.45, 0.3, "one column = one case, three runs", size=8.8)
    for x, c, t in ((x0, AGENT, "correct"), (x0 + 2.0, empty, "not correct, the tests still fail")):
        ax.add_patch(FancyBboxPatch((x, 4.5), 0.26, 0.26, lw=0, boxstyle="round,pad=0,rounding_size=0.05", fc=c)), note(ax, x + 0.4, 4.62, t, INK, ha="left", size=8.8)
    save(f, "repairs")


def tools_chart():
    f, ax = plt.subplots(figsize=(6.3, 2.35))
    names = (("no tools", "1_first_version/questions_no_tools.jsonl", ALONE), ("first version\nof the tools", "1_first_version/questions.jsonl", "#B5A5D3"),
             ("new version\nof the tools", "2_new_tool_design/questions.jsonl", AGENT))
    for i, (_, file, color) in enumerate(names):
        rows = load(RESULTS / "development" / file)
        n = sum(map(correct, rows))
        ax.barh(i, n, 0.56, color=color, zorder=2), ax.text(n + 1.2, i, f"{n}", va="center", fontsize=11, weight="bold", color=INK)
    ax.set(xlim=(0, len(rows)), ylim=(2.5, -0.5), xticks=[0, 30, 60, 90], xlabel=f"correct answers, out of {len(rows)}")
    ax.set_yticks(range(3), [n[0] for n in names], fontsize=9.2, color=INK)
    ax.spines["left"].set_visible(False), ax.grid(axis="x"), f.tight_layout(pad=0.4)
    save(f, "tools")


def speed_chart():
    speed = json.loads((RESULTS / "speed_epyc7452.json").read_text())["million_updates_per_second"]
    points = [(int(k.split()[1]), v) for k, v in speed.items() if k.startswith("fdtd")]
    f, ax = plt.subplots(figsize=(6.3, 2.35))
    ax.plot(*zip(*points), "o-", color=PYTHON, lw=2, ms=7, mec="white", mew=1.4)
    for n, v in points:
        ax.text(n, v + 45, f"{int(v + 0.5)}", ha="center", fontsize=9.4, weight="bold")
    ax.set(xscale="log", ylim=(0, 590), xlim=(600, 1.7e6), yticks=[0, 200, 400], xlabel="number of grid cells", ylabel="million updates\nper second")
    ax.set_xticks([p[0] for p in points], [f"{p[0]:,}".replace(",", " ") for p in points]), ax.minorticks_off()
    ax.grid(axis="y"), f.tight_layout(pad=0.4)
    save(f, "speed")


def grid_error():
    f, ax = plt.subplots(figsize=(6.3, 2.5))
    h2, R, exact = (60 / DATA["cells"]) ** 2, DATA["film_fdtd"], float(DATA["film_exact"])
    slope = np.sum(h2 * (R - exact)) / np.sum(h2**2)
    ax.plot([0, h2.max()], [exact, exact + slope * h2.max()], color=LINE, lw=2, zorder=1)
    ax.plot(h2, R, "o", color=PYTHON, ms=7.5, mec="white", mew=1.2, zorder=3, label="Python code")
    ax.plot([0], [exact], "D", color=CPP, ms=8, mec="white", mew=1.2, zorder=3, clip_on=False, label="exact value")
    ax.set(xlabel="(cell size)², smaller cells to the left", ylabel="reflected part R", xticks=[], yticks=[0.144, 0.146, 0.148])
    ax.grid(axis="y"), ax.legend(frameon=False, fontsize=8.8, loc="lower left"), f.tight_layout(pad=0.4)
    save(f, "grid_error")


def bootstrap():
    rows = load(RESULTS / "final/gpt-oss-20b/questions.jsonl")
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["id"]].append(r["correct"])
    per_task = np.array([np.mean(v) for v in tasks.values()])
    means = 100 * np.random.default_rng(0).choice(per_task, size=(10_000, len(per_task))).mean(axis=1)  # same draws as evals/report.py
    rate, low, high = interval(rows, "id", correct)
    f, ax = plt.subplots(figsize=(6.3, 2.4))
    step = 100 / len(rows)
    edges = (np.arange(np.floor(means.min() / step), np.ceil(means.max() / step) + 2) - 0.5) * step
    count, _ = np.histogram(means, edges)
    mid = 0.5 * (edges[1:] + edges[:-1])
    ax.bar(mid, count, 0.86 * step, color=[AGENT if low - 0.01 <= m <= high + 0.01 else "#DDE1E8" for m in mid], zorder=2)
    top = count.max()
    ax.annotate("", (low - step / 2, 1.12 * top), (high + step / 2, 1.12 * top), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.3, shrinkA=0, shrinkB=0))
    ax.text(rate, 1.17 * top, f"95 % of the draws: {low:.0f} to {high:.0f} %", ha="center", va="bottom", fontsize=9.4, weight="bold")
    ax.set(ylim=(0, 1.36 * top), xlim=(74, 98), yticks=[], xlabel="correct answers in one draw of 30 questions (%)"), ax.spines["left"].set_visible(False)
    f.tight_layout(pad=0.4)
    save(f, "interval")


if __name__ == "__main__":
    for draw in (overview, physics, file_format, agent_loop, pipeline, repair_agent, judge, wrong_repair, same_wrong_input,
                 tool_input, results_chart, questions_chart, repairs_chart, tools_chart, speed_chart, grid_error, bootstrap):
        draw()
        print("wrote", draw.__name__)
