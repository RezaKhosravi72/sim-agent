"""The web service and the MCP server, without a model."""
import asyncio

import pytest
from fastapi.testclient import TestClient
from mcp import Client

from sim_agent.agent import Run
from sim_agent.mcp_server import server
from sim_agent.service import app, get_agent


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("SIM_AGENT_DB", str(tmp_path / "runs.sqlite"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def use(agent):
    app.dependency_overrides[get_agent] = lambda: agent


def test_ask_stores_the_run(web):
    use(lambda q: Run(q, "claude-haiku-5-5", "finished", {"value": 0.04}, [{"tool": "run_fdtd"}], 10_000, 2_000, 3.2))
    reply = web.post("/ask", json={"question": "What does glass reflect?"}).json()
    assert reply["answer"] == {"value": 0.04} and reply["cost_usd"] == pytest.approx(0.002)
    stored = web.get("/runs").json()
    assert len(stored) == 1 and stored[0]["question"] == "What does glass reflect?" and stored[0]["tool_calls"] == 1


def test_a_model_on_the_cluster_has_no_price(web):
    use(lambda q: Run(q, "local", "finished", {"value": 0.04}))
    assert web.post("/ask", json={"question": "What does glass reflect?"}).json()["cost_usd"] is None


def test_errors(web):
    def broken(q):
        raise ConnectionError
    use(broken)
    assert web.post("/ask", json={"question": "What does glass reflect?"}).status_code == 502
    assert web.post("/ask", json={"question": ""}).status_code == 422
    assert web.get("/health").json() == {"status": "ok"}


def test_mcp_server():
    async def talk():
        async with Client(server, raise_exceptions=True) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            good = await c.call_tool("run_transfer_matrix", {"wavelength_nm": 600, "layer_thickness_nm": [], "layer_refractive_index": [], "n_right": 1.5})
            bad = await c.call_tool("run_fdtd", {"wavelength_nm": 600, "layer_thickness_nm": [-1], "layer_refractive_index": [1.5]})
            return tools, good, bad
    tools, good, bad = asyncio.run(talk())
    assert set(tools) == {"run_fdtd", "run_transfer_matrix", "scan_wavelength"}
    assert good.structured_content["R"] == pytest.approx(0.04)
    assert bad.is_error and "thickness_nm must be > 0" in bad.content[0].text
