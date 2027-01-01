# Details

## Files

| part | file |
|---|---|
| file format between Python and C++ | [`interface.py`](../src/sim_agent/interface.py) |
| the two codes | [`codes.py`](../src/sim_agent/codes.py) runs [fdtd1d](https://github.com/RezaKhosravi72/fdtd1d) and [`transfer_matrix.cpp`](../src/sim_agent/transfer_matrix.cpp) |
| tools of the question agent | [`tools.py`](../src/sim_agent/tools.py) |
| agent loop, without a framework | [`agent.py`](../src/sim_agent/agent.py) |
| repair agent | [`repair.py`](../src/sim_agent/repair.py) |
| MCP server and web service | [`mcp_server.py`](../src/sim_agent/mcp_server.py), [`service.py`](../src/sim_agent/service.py) |
| questions, repair cases, grading | [`evals/`](../evals) |
| pipelines | [GitHub](../.github/workflows/ci.yml), [GitLab](../.gitlab-ci.yml) |
| Slurm scripts | [`cluster/`](../cluster) |
| figures | [`make_figures.py`](figures/make_figures.py) |

## Questions

| | correct | success rate (95 % interval) | seconds | tool calls |
|---|---|---|---|---|
| Qwen4-35B, with the codes | 88 of 90 | 98 % (94 to 100 %) | 7 | 3 |
| Qwen4-35B, without the codes | 77 of 90 | 86 % (74 to 94 %) | 20 | 1 |
| gpt-oss-20b, with the codes | 78 of 90 | 87 % (80 to 93 %) | 6 | 3 |
| gpt-oss-20b, without the codes | 67 of 90 | 74 % (61 to 87 %) | 10 | 1 |

Seconds and calls are medians. Handing in the answer counts as a call. Qwen4-35B is the 8-bit version `Qwen4-35B-A3B-FP8`. No temperature was set, so the defaults of the model server apply. A question run has at most 12 replies, a repair run 30.

The gain is 12 points for both models: 2 to 23 for Qwen4-35B, −2 to 27 for gpt-oss-20b. In 7 of its 13 failed runs without the codes, Qwen4-35B reached the limit for one reply (8 000 tokens). If these 7 runs counted as correct, its gain would be 4 points (−2 to 13).

**Failures with the codes, gpt-oss-20b (12 runs)**

- 5: the number was right, but the agent did not hand it in.
- 3: wrong layer thickness in a quarter-wave mirror. Both codes agreed, because both got the same wrong input.
- 2: the tool call was not valid JSON, three times in a row.
- 1: the question gave no wavelength, and the agent used the thickness instead.
- 1: the agent argued that a film in air always reflects. A film that is a whole number of half waves thick does not.

**Failures with the codes, Qwen4-35B (2 runs):** the number was right, but the agent did not say what kind of number it is.

## The first version of the tools

Measured with gpt-oss-20b on the development questions: the final questions with other numbers.

| | correct | success rate (95 % interval) |
|---|---|---|
| without tools | 46 of 90 | 51 % (38 to 64 %) |
| first version | 39 of 90 | 43 % (34 to 52 %) |
| new version | 83 of 90 | 92 % (84 to 98 %) |

The first version showed no gain: −8 points (−23 to 8). In 41 of its 51 failed runs the answer was right, but its form was wrong. In 32 of them the model wrote the answer as text and never made the last call. In 9 only the unit was wrong.

The first two rows were measured with the first form of the answer, which had a free text field for the unit.

## Repairs

![Correct repairs per case for both models](figures/repairs.png)

| | correct | success rate (95 % interval) | seconds | tool calls |
|---|---|---|---|---|
| Qwen4-35B | 49 of 54 | 91 % (80 to 100 %) | 61 | 9 |
| gpt-oss-20b | 38 of 54 | 70 % (56 to 83 %) | 75 | 10 |

- **Qwen4-35B:** all 5 failed runs reached the limit for one reply (16 000 tokens), and nothing had been changed.
- **gpt-oss-20b:** in all 16 failed runs the tests still failed at the end. In 2 of them the agent changed correct code to fit a wrong test.

**Second series.** All repairs ran again with 32 000 tokens per reply and twice the context length: 51 of 54 for Qwen4-35B, 40 of 54 for gpt-oss-20b. Two more correct runs per model do not show that the higher limit helps.

**Three wrong repairs passed all tests.**

- Pilot (15 early runs on four cases), once with each model: T = n_right |t|² instead of (n_right / n_left) |t|². The tests check T only for n_left = 1.
- Second series, gpt-oss-20b: the Python code called the C++ code for every stack with more than one layer. The run ended at the step limit.

**Writes outside the source folder.** The program refused two, both in the second series. In one the agent wanted to change the reference formula to fit a wrong test. In the other it wanted to add lines to a test to print intermediate values.

## Speed

One core of an AMD EPYC 7452, median of five runs, in million updates per second. An update is one cell in one time step; for the C++ code it is one matrix, with the time for the text files included.

| Python code, 1 000 cells | 10 000 | 100 000 | 1 000 000 | C++ code |
|---|---|---|---|---|
| 42 | 240 | 467 | 224 | 17 |

## Other ways to run it

**Show one stored run.** The second command shows the wrong repair of the README.

```bash
python -m evals.show results/final/qwen4-35b/repairs.jsonl power-factor 0
python -m evals.show results/second_repair_run/gpt-oss-20b/repairs.jsonl rounded-edges 0
```

**Web service.** It has no login. Use it only in a network that you trust.

```bash
uvicorn sim_agent.service:app --port 8001
curl -X POST localhost:8001/ask -H 'content-type: application/json' -d '{"question": "What is the reflectance of a 140 nm thick glass film (n = 1.5) in air at 700 nm?"}'
```

**MCP server.** Start `sim-agent-mcp` from a program that speaks the Model Context Protocol.

**Claude as the model.** Without `SIM_AGENT_BASE_URL` and `SIM_AGENT_MODEL` the agents use Claude. They need a key, for example in `ANTHROPIC_API_KEY`. This is prepared, but not tried yet.

**The whole evaluation on a Slurm cluster.** Wait for the first job before you start the next two, and for these before the last line.

```bash
export SIM_HOME=/path/with/100GB
sbatch -p <cpu partition> cluster/setup.sbatch
sbatch -p <gpu partition> --gres=gpu:a100:1 cluster/evaluate.sbatch gpt-oss-20b
sbatch -p <gpu partition> --gres=gpu:a100:2 cluster/evaluate.sbatch qwen4-35b
python -m evals.report $SIM_HOME/results/gpt-oss-20b $SIM_HOME/results/qwen4-35b
```

These commands use the context length of the second repair series (131 072 tokens) and the reply limit of the first (16 000). `REPAIR_TOKENS=32000` sets the limit of the second.

## What was tested

| tested | not tested |
|---|---|
| the 43 tests, on a cluster and on GitHub | the GitLab pipeline |
| the web service with a model, in an Apptainer container | the web service with a model, in the Docker image |
| the MCP server with the MCP Inspector and a small client | the MCP server in Claude Desktop |
| `sim-agent-repair` with a model and a fault in the file format | the agents with Claude as the model |
| the Docker image: it builds, and the service starts | |

## Limits

- The final questions do not show how the agent handles a new kind of question.
- Four of the 18 repair cases were also in the pilot, after which the instructions, the search tool and the reply limit were changed.
- Three runs per task and 18 to 30 tasks give wide intervals.
- Between the two repair series three source files changed: `codes.py` (compiling, error messages), `mcp_server.py` (error messages) and `repair.py` (the reply limit became an option).
- The stored runs keep every tool call, except 17 of the 720 question runs, which ended with invalid JSON. In three repair runs `CLUSTER_FOLDER` replaces a path.
- After the last runs small changes were made to the code. For example, the last check of a repair now uses a fresh copy. The instructions and the descriptions of the tools are the same.
