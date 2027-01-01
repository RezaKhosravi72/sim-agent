"""The agent loop, written out in plain Python: the model asks for a tool, this code runs it, the model sees the result.

The same loop drives the question agent (ask.py) and the repair agent (repair.py). The model is reached through the
Anthropic SDK. SIM_AGENT_BASE_URL decides which model answers:
    set       an open model on your own server; vLLM offers the same Messages API (see cluster/)
    not set   Claude, with the credentials the SDK finds
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Callable

import anthropic
from anthropic import beta_tool

CLAUDE = "claude-opus-5-6"


@dataclass
class Run:
    """Everything that happened in one run. It can be stored as one line of JSON."""

    task: str
    model: str
    status: str = "running"  # finished, step_limit, no_answer, or the reason why the model stopped
    final: dict | None = None  # the arguments of the finishing tool
    steps: list[dict] = field(default_factory=list)  # tool, input, output, error, seconds
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    text: str = ""  # what the model wrote outside of tools, for example a question back

    def as_dict(self) -> dict:
        return asdict(self)


def make_client() -> tuple[anthropic.Anthropic, str, dict]:
    """Client, model name and extra request options for the chosen model."""
    url = os.environ.get("SIM_AGENT_BASE_URL")
    if url:
        return anthropic.Anthropic(base_url=url, api_key="not-needed", timeout=600), os.environ.get("SIM_AGENT_MODEL", "local"), {}
    # if a safety filter stops the request by mistake, the API repeats it with another Claude model ("fallbacks")
    extra = {"output_config": {"effort": "medium"}, "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    return anthropic.Anthropic(), os.environ.get("SIM_AGENT_MODEL", CLAUDE), extra


def run_agent(task: str, system: str, tools: list[Callable], finish: Callable, *, max_steps: int = 12, max_tokens: int = 8000,
              client=None, model: str | None = None, extra: dict | None = None) -> Run:
    """Let the model work on `task` until it calls the tool `finish`, or until a limit is reached."""
    if client is None:
        client, model, extra = make_client()
    known = {t.name: t for t in map(beta_tool, [*tools, finish])}
    schemas = [t.to_dict() for t in known.values()]
    messages = [{"role": "user", "content": task}]
    run, start, reminded = Run(task, model or "test"), time.perf_counter(), False

    for _ in range(max_steps):
        reply = _ask_model(client, model=run.model, max_tokens=max_tokens, system=system, tools=schemas, messages=messages, **(extra or {}))
        run.input_tokens += reply.usage.input_tokens + (getattr(reply.usage, "cache_read_input_tokens", 0) or 0)
        run.output_tokens += reply.usage.output_tokens
        messages.append({"role": "assistant", "content": reply.content})
        text = "".join(block.text for block in reply.content if block.type == "text")
        run.text += text

        if reply.stop_reason not in ("tool_use", "end_turn"):  # cut off, refused, ...
            run.status = str(reply.stop_reason)
            break
        calls = [b for b in reply.content if b.type == "tool_use"] or _call_written_as_text(text, finish.__name__)
        if calls:
            results = [_call(known, block, run) for block in calls]
            if run.final is not None:
                run.status = "finished"
                break
            messages.append({"role": "user", "content": results if reply.stop_reason == "tool_use" else results[0]["content"]})
        elif not reminded:
            reminded = True
            messages.append({"role": "user", "content": f"Finish by calling the tool {finish.__name__}."})
        else:
            run.status = "no_answer"
            break
    else:
        run.status = "step_limit"
    run.seconds = round(time.perf_counter() - start, 2)
    return run


def _ask_model(client, **request):
    """vLLM answers with error 400 if the model wrote a tool call that is not valid JSON. Asking again usually helps."""
    for attempt in range(3):
        try:
            return client.beta.messages.create(**request)
        except anthropic.BadRequestError:
            if attempt == 2:
                raise


def _call_written_as_text(text: str, name: str) -> list:
    """Open models sometimes write the arguments of the finishing tool as plain JSON text. Treat this as the call."""
    try:
        arguments = json.loads(text)
    except ValueError:
        return []
    return [SimpleNamespace(id="text", name=name, input=arguments)] if isinstance(arguments, dict) else []


def _call(known: dict, block, run: Run) -> dict:
    """Run one tool. An error goes back to the model as text, so that it can correct its input."""
    start, error = time.perf_counter(), False
    try:
        if block.name not in known:
            raise ValueError(f"there is no tool {block.name!r}; the tools are {sorted(known)}")
        output = known[block.name].call(block.input)
        output = output if isinstance(output, str) else json.dumps(output)
    except Exception as e:  # noqa: BLE001  (any failure of a tool is information for the model)
        output, error = f"Error: {e}", True
    run.steps.append({"tool": block.name, "input": block.input, "output": output, "error": error,
                      "seconds": round(time.perf_counter() - start, 3)})
    if block.name == list(known)[-1] and not error:
        run.final = dict(block.input)
    return {"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": error}
