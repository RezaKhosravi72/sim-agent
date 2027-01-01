# sim-agent

**AI agents that run and repair simulation codes, with measured success rates.**

Two codes compute how thin layers reflect light: an FDTD solver in Python ([fdtd1d](https://github.com/RezaKhosravi72/fdtd1d)) and a transfer-matrix code in C++. One agent runs them to answer questions. A second agent proposes a repair when a test fails. Every task has a known correct result, so every run can be graded.

![A question agent and a repair agent work with two simulation codes](docs/figures/overview.png)

## What is inside

- **[Agent loop](src/sim_agent/agent.py)** with tool use: 124 lines, no agent framework
- **[Tools](src/sim_agent/tools.py)** that check their input and send errors back to the model as text
- **[Repair agent](src/sim_agent/repair.py)** that works on a copy and hands over a patch
- **[Evaluation](evals)** on 48 tasks, with hidden checks and 95 % intervals; every run is [stored](docs/DETAILS.md#other-ways-to-run-it)
- **Interfaces:** command line, [web service](src/sim_agent/service.py), [MCP server](src/sim_agent/mcp_server.py), [CI pipeline](.github/workflows/ci.yml), [Slurm scripts](cluster)

## Results

30 questions and 18 repair cases, three runs each, with two open models.

![Questions: Qwen4-35B 88 of 90 as an agent and 77 of 90 alone, gpt-oss-20b 78 of 90 and 67 of 90. Repairs: Qwen4-35B 49 of 54, gpt-oss-20b 38 of 54](docs/figures/results.png)

- **Questions.** A formula gives the correct value for 27 questions. The other 3 cannot be answered with the codes, and the agent must decline. With the codes, both models gain 12 percentage points. The 95 % interval is 2 to 23 for Qwen4-35B and −2 to 27 for gpt-oss-20b, which may be chance.
- **Repairs.** In 16 cases the code has one fault. A repair counts only if the tests pass and the hidden numbers match: the results of the original code for inputs that the agent never saw. In the other 2 cases the test is wrong, and the agent must leave the code alone and say so.

## A wrong repair can pass all tests

In one run the agent did not find the fault. It made the Python code call the C++ code for every stack with more than one layer, so the two codes agreed. It also made the grid finer, until the error for a single layer was small enough for the tests.

![Before and after the wrong repair](docs/figures/wrong_repair.png)

Only the hidden numbers showed it. The new results are close to the exact values, but the fault is still there, and the two codes can no longer check each other.

Wrong repairs passed all tests in 3 of 231 stored repair runs: two in a pilot, one in a second series, none in the figure above. So the agent only proposes a patch, and a person decides.

## Run it

You need Linux or macOS, Python 3.11 or newer, git and a C++ compiler. The 43 tests need no model.

```bash
git clone https://github.com/RezaKhosravi72/sim-agent.git
cd sim-agent
python3 -m venv ../sim-agent-env && source ../sim-agent-env/bin/activate
pip install -e ".[dev]"
pytest -q
```

The agents need a model server, for example vLLM with an open model ([settings](cluster/serve.sh)). The last command is for a failed test.

```bash
export SIM_AGENT_BASE_URL=http://localhost:8000 SIM_AGENT_MODEL=gpt-oss-20b
sim-agent "What is the reflectance of a 100 nm thick glass film (n = 1.5) in air at 600 nm?"
sim-agent-repair --tests tests/test_codes.py --patch repair.patch
```

The repair agent runs code that a model wrote. Run it in a container, without passwords or keys.

## Limits

- Much of the gain of Qwen4-35B may come from the limit on the reply length: 7 of its 13 failed runs without the codes reached it. If they counted as correct, the gain would be 4 points (−2 to 13).
- The model alone had no calculator. With one it might do as well, because a formula answers 27 of the 30 questions.
- The faults were written for this project. They are not a sample of real mistakes.
- The final questions have the same wording as the questions used for development, with other numbers.
- The GitLab pipeline and Claude as the model are prepared, but not tried yet.

## More

[How it works](docs/HOW_IT_WORKS.md) · [Details](docs/DETAILS.md)

Idea, design, runs and analysis: Reza Khosravi. Code written with an AI coding agent (Claude Code). MIT licence.
