"""The agent loop, the grader and the rules, with a scripted model."""
import json
from pathlib import Path

import pytest

from evals.grade import grade
from evals.make_tasks import tasks
from sim_agent.ask import ask
from sim_agent.interface import InputError
from sim_agent.tools import run_fdtd, run_transfer_matrix as tmm_tool, scan_wavelength

from .fake_model import FakeClient, call, text

GLASS = dict(layer_thickness_nm=[100], layer_refractive_index=[1.5])


def test_question_tool_answer():
    model = FakeClient(call("run_fdtd", wavelength_nm=600, **GLASS),
                       call("submit_answer", can_be_computed=True, value=0.148, explanation="FDTD"))
    run = ask("What does a 100 nm glass film reflect at 600 nm?", client=model, model="fake")
    assert (run.status, run.final["value"], len(run.steps)) == ("finished", 0.148, 2)
    assert json.loads(run.steps[0]["output"])["R"] == pytest.approx(0.1479, abs=2e-3)
    assert (run.input_tokens, run.output_tokens) == (200, 20)
    result = model.requests[1]["messages"][-1]["content"][0]  # what the model saw after its first call
    assert result["type"] == "tool_result" and result["is_error"] is False


def test_errors_go_back_to_the_model():
    model = FakeClient(call("run_fdtd", wavelength_nm=600, layer_thickness_nm=[-100], layer_refractive_index=[1.5]), call("no_such_tool"), call("run_fdtd", **GLASS),
                       call("submit_answer", can_be_computed=True, value=1, explanation=""))
    run = ask("?", client=model, model="fake")
    assert [s["error"] for s in run.steps] == [True, True, True, False]
    assert "thickness_nm must be > 0" in run.steps[0]["output"]


def test_the_model_is_reminded_once():
    model = FakeClient(text("It is 0.148."), call("submit_answer", can_be_computed=True, value=0.148, explanation=""))
    assert ask("?", client=model, model="fake").status == "finished"
    assert ask("?", client=FakeClient(text("a"), text("b")), model="fake").status == "no_answer"


def test_the_loop_has_a_limit():
    model = FakeClient(*[call("run_transfer_matrix", wavelength_nm=600, **GLASS)] * 5)
    assert ask("?", client=model, model="fake", max_steps=5).status == "step_limit"


def test_an_incomplete_answer_is_not_accepted():
    model = FakeClient(call("submit_answer", can_be_computed=True, explanation="no number"),
                       call("submit_answer", can_be_computed=False, explanation="the wavelength is missing"))
    run = ask("?", client=model, model="fake")
    assert run.steps[0]["error"] and run.final["can_be_computed"] is False


def test_tools():
    a, b = run_fdtd(600, **GLASS), tmm_tool(600, **GLASS)
    assert abs(a["R"] - b["R"]) < 2e-3
    s = scan_wavelength(500, 700, [200], [1.5])
    assert s["smallest_R"][0] == 600
    with pytest.raises(InputError, match="Each layer needs one of both"):
        run_fdtd(600, [100, 200], [1.5])


def test_an_answer_written_as_text_counts():
    written = text('{"can_be_computed": true, "value": 0.148, "quantity": "power_fraction", "explanation": "FDTD"}')
    run = ask("?", client=FakeClient(written), model="fake")
    assert run.status == "finished" and run.final["value"] == 0.148


def test_per_cent_is_sent_back():
    good = dict(can_be_computed=True, quantity="power_fraction", explanation="")
    run = ask("?", client=FakeClient(call("submit_answer", value=4.0, **good), call("submit_answer", value=0.04, **good)), model="fake")
    assert "For 4 per cent give 0.04" in run.steps[0]["output"] and run.final["value"] == 0.04


def task(kind="fraction", value=0.04, tolerance=0.004):
    return {"kind": kind, "value": value, "tolerance": tolerance}


def answer(value=None, quantity="power_fraction", possible=True):
    return {"status": "finished", "final": {"can_be_computed": possible, "value": value, "quantity": quantity}}


@pytest.mark.parametrize("t, r, correct", [
    (task(), answer(0.0412), True), (task(), answer(0.05), False), (task(), answer(0.04, "length_nm"), False),
    (task("length", 600, 3), answer(602, "length_nm"), True), (task("length", 600, 3), answer(0.6, "length_nm"), False),
    (task("count", 7, 0), answer(7, "other_number"), True), (task("count", 7, 0), answer(6, "other_number"), False),
    (task("none", None), answer(possible=False), True), (task("none", None), answer(0.04), False), (task(), answer(possible=False), False),
    (task(), {"status": "step_limit", "final": None}, False),
])
def test_grader(t, r, correct):
    assert grade(t, r)[0] is correct


@pytest.mark.parametrize("name", ["development", "final"])
def test_the_30_tasks(name):
    stored = json.loads((Path(__file__).parents[1] / "evals" / f"tasks_{name}.json").read_text())
    assert stored == tasks(name) and len({t["question"] for t in stored}) == 30
