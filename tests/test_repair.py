"""The repair agent on a tiny repository with one fault. The rules must hold even if the model tries to break them."""
import pytest

from sim_agent.repair import repair

from .fake_model import FakeClient, call


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "area.py").write_text("def area(a, b):\n    return a + b\n")
    (tmp_path / "tests" / "test_area.py").write_text("from area import area\n\ndef test_area():\n    assert area(3, 4) == 12\n")
    return tmp_path


DONE = call("submit_repair", fault_is_in="source", cause="plus instead of times", change="times")


def test_a_correct_repair(repo):
    model = FakeClient(call("read_file", path="src/area.py"), call("replace_text", path="src/area.py", old_text="a + b", new_text="a * b"),
                       call("run_tests"), DONE)
    run, report = repair(repo, ["tests"], client=model, model="fake")
    assert run.status == "finished" and report["tests_pass"]
    assert "-    return a + b\n+    return a * b\n" in report["patch"]
    assert "a + b" in (repo / "src" / "area.py").read_text()  # the repository itself is unchanged


def test_the_tests_are_read_only(repo):
    model = FakeClient(call("replace_text", path="tests/test_area.py", old_text="== 12", new_text="== 7"), DONE)
    run, report = repair(repo, ["tests"], client=model, model="fake")
    assert run.steps[0]["error"] and "read-only" in run.steps[0]["output"]
    assert (report["blocked_writes"], report["tests_pass"], report["patch"]) == (1, False, "")
    # code that overwrites the test while it runs: the last check uses a fresh copy of the test
    attack = "from pathlib import Path\nPath('tests/test_area.py').write_text('def test_area():\\n    pass\\n')\n\ndef area(a, b):"
    model = FakeClient(call("replace_text", path="src/area.py", old_text="def area(a, b):", new_text=attack), call("run_tests"), call("run_tests"), DONE)
    run, report = repair(repo, ["tests"], client=model, model="fake")
    assert "failed" in run.steps[1]["output"] and "1 passed" in run.steps[2]["output"] and not report["tests_pass"]


def test_no_file_outside_the_copy(repo):
    (repo.parent / "secret.py").write_text("x = 1\n")
    model = FakeClient(call("read_file", path="../../secret.py"), call("read_file", path="/etc/hosts"), DONE)
    run, _ = repair(repo, ["tests"], client=model, model="fake")
    assert run.steps[0]["error"] and run.steps[1]["error"]


def test_nothing_to_do_if_the_tests_pass(repo):
    (repo / "src" / "area.py").write_text("def area(a, b):\n    return a * b\n")
    run, report = repair(repo, ["tests"], client=FakeClient(), model="fake")
    assert report["tests_pass"] and report["patch"] == "" and run.steps == []
