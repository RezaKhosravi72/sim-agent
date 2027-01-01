"""Command line:  sim-agent "What is the reflection of a 200 nm glass slab (n = 1.5) at 600 nm?" """
from __future__ import annotations

import sys

from .ask import ask


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    try:
        run = ask(sys.argv[1])
    except Exception as e:  # no traceback for the usual cause: no model server
        sys.exit(f"no answer ({type(e).__name__}: {e}). Is SIM_AGENT_BASE_URL set, and does the model server run?")
    for i, s in enumerate(run.steps, 1):
        print(f"{i}. {s['tool']}({s['input']})\n   -> {s['output'][:300]}")
    if run.text:
        print(f"\nthe model wrote: {run.text[:1000]}")
    print(f"\nstatus: {run.status}\nanswer: {run.final}\n{run.seconds} s, {run.input_tokens} input and {run.output_tokens} output tokens, model {run.model}")


if __name__ == "__main__":
    main()
