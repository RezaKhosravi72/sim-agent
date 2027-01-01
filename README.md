# sim-agent

AI agents that run and repair simulation codes, with measured success rates.

Two codes compute how thin layers reflect light. One agent runs them to answer questions. A second agent proposes a repair when a test fails. Every task has a known correct result, so every run can be graded.

![A question agent and a repair agent work with two simulation codes](docs/figures/overview.png)

## Results

30 questions and 18 repair cases, three runs each, with two open models.

| model | questions, with the codes | questions, without the codes | repairs |
|---|---|---|---|
| Qwen4-35B | **88 of 90** | 77 of 90 | **49 of 54** |
| gpt-oss-20b | 78 of 90 | 67 of 90 | 38 of 54 |

- **Questions.** For 27 questions a formula gives the correct value. The other 3 cannot be answered with the codes, and the agent must decline. For Qwen4-35B the codes add 12 percentage points (95 % interval 2 to 23). A part of this gain may come from the limit on the reply length: 7 of the 13 failed runs without the codes reached it. For gpt-oss-20b the gain is also 12 points (−2 to 27), so it may be chance.
- **Repairs.** In 16 cases the code has one fault. A repair counts only if the tests pass and the hidden numbers match: correct results for inputs that the agent never saw. In the other 2 cases the test is wrong. The agent must leave the code alone and say so.

## A wrong repair can pass all tests

In one run the agent did not find the fault. It made the Python code call the C++ code for every stack with more than one layer, so the two codes agreed. It also made the grid much finer, so the error for a single layer became small enough for the tests.

![Before and after the wrong repair](docs/figures/wrong_repair.png)

Only the hidden numbers showed it. Wrong repairs passed all tests in 3 of 231 stored repair runs: two in a pilot, one in a second series, none in the table above. So the agent only proposes a patch, and a person decides.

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
sim-agent "What is the reflectance of a 140 nm thick glass film (n = 1.5) in air at 700 nm?"
sim-agent-repair --tests tests/test_codes.py --patch repair.patch
```

The repair agent runs code that a model wrote. Run it in a container, without passwords or keys.

## Limits

- The faults were written for this project. They are not a sample of real mistakes.
- The final questions have the same wording as the questions used for development, with other numbers.
- Not run yet: the GitHub and GitLab pipelines, the Docker image, and the agents with Claude as the model.
- An AI coding agent (Claude Code) wrote the code, the test cases and this text.

## More

[How it works](docs/HOW_IT_WORKS.md) · [Details](docs/DETAILS.md) · [Stored runs](results)

MIT licence
