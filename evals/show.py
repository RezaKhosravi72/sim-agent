"""Show one stored run as readable text: every tool call, what came back, and the result.

Run:  python -m evals.show results/final/qwen4-35b/repairs.jsonl power-factor 0
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    file, name, repeat = sys.argv[1:]
    for r in map(json.loads, Path(file).read_text().splitlines()):
        if name == r.get("case", r.get("id")) and int(repeat) == r["repeat"]:
            break
    else:
        sys.exit(f"{file} has no run {name} {repeat}")
    print(r.get("task", ""))
    for i, s in enumerate(r.get("steps", []), 1):
        print(f"\n--- {i}. {s['tool']}")
        print("\n".join(f"{k}: {v}" for k, v in s["input"].items()) if isinstance(s["input"], dict) else s["input"])
        print(f"{'ERROR ' if s['error'] else ''}-> {s['output'][:1500]}")
    print(f"\n=== {r.get('result') or r['reason']}")
    if r.get("patch"):
        print(f"cause: {r.get('cause', 'none, the agent did not hand in a repair')}\n\n{r['patch']}")


if __name__ == "__main__":
    main()
