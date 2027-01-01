"""The question agent as a web service. Every finished run is stored in SQLite.

Start:  uvicorn sim_agent.service:app
Ask:    curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question": "..."}'
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .ask import ask

app = FastAPI(title="sim-agent")

TABLE = """CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, time TEXT, model TEXT, question TEXT, status TEXT, answer TEXT,
    tool_calls INTEGER, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, seconds REAL, steps TEXT)"""

# US dollars per million tokens (input, output), price list of December 2026. A model on your own cluster has no price per token.
PRICES = {"claude-opus-5-6": (4.0, 20.0), "claude-sonnet-5-6": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=2000)


def database() -> sqlite3.Connection:
    db = sqlite3.connect(os.environ.get("SIM_AGENT_DB", "runs.sqlite"))
    db.row_factory = sqlite3.Row
    db.execute(TABLE)
    return db


def get_agent():
    """The function that answers. The tests replace it, so that they need no model."""
    return ask


@app.post("/ask")
def post_ask(q: Question, agent=Depends(get_agent)) -> dict:
    try:
        run = agent(q.question)
    except Exception as e:  # the model server is down, the key is missing, ...
        raise HTTPException(502, f"no answer from the model: {type(e).__name__}") from e
    price = PRICES.get(run.model)
    cost = None if price is None else (run.input_tokens * price[0] + run.output_tokens * price[1]) / 1e6
    with closing(database()) as db, db:
        row = db.execute(
            "INSERT INTO runs (time, model, question, status, answer, tool_calls, input_tokens, output_tokens, cost_usd, seconds, steps)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), run.model, q.question, run.status, json.dumps(run.final),
             len(run.steps), run.input_tokens, run.output_tokens, cost, run.seconds, json.dumps(run.steps)))
    return {"id": row.lastrowid, "status": run.status, "answer": run.final, "tool_calls": len(run.steps), "cost_usd": cost, "seconds": run.seconds}


@app.get("/runs")
def get_runs(limit: int = 20) -> list[dict]:
    with closing(database()) as db:
        rows = db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (min(max(limit, 1), 200),)).fetchall()
    return [{**dict(r), "answer": json.loads(r["answer"]), "steps": json.loads(r["steps"])} for r in rows]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
