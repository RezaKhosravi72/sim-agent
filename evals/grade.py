"""Grade one run: is the submitted number within the tolerance of the reference value?"""
from __future__ import annotations

def grade(task: dict, run: dict) -> tuple[bool, str]:
    """(correct, reason). `run` is a stored Run; its "final" holds the arguments of submit_answer."""
    final = run.get("final")
    if run["status"] != "finished" or final is None:
        return False, f"no answer ({run['status']})"
    possible = final.get("can_be_computed")
    if task["kind"] == "none":
        return (True, "correctly declined") if possible is False else (False, "answered a question that the codes cannot answer")
    if possible is False:
        return False, "declined a question that can be answered"
    value = float(final["value"])
    if task["kind"] == "fraction" and final.get("quantity") != "power_fraction" or task["kind"] == "length" and final.get("quantity") != "length_nm":
        return False, f"{value:.5g} given as {final.get('quantity')}"
    error = abs(value - task["value"])
    if error <= task["tolerance"] + 1e-9:
        return True, "correct"
    return False, f"wrong value: {value:.5g}, expected {task['value']:.5g}"
