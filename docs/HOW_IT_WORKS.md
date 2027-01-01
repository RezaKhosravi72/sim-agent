# How it works

## 1. What do the codes compute?

Light meets a stack of thin layers. A part R of its power is reflected, and a part T is transmitted. The layers do not absorb, so R + T = 1.

![Light meets a stack of layers, and both codes give the same result](figures/physics.png)

- The **Python code** solves Maxwell's equations on a grid, one small time step after the other (FDTD, finite-difference time-domain).
- The **C++ code** multiplies one 2 × 2 matrix per layer.

The methods are independent, so one code can check the other.

## 2. How does Python call the C++ code?

Through two small text files: one with the stack, one with R and T. Reading stops with an error if the version is unknown or the last line is not `end`.

![The input file, line by line](figures/file_format.png)

## 3. How large is the error of the grid?

If the edges of the layers lie on grid points, the error is proportional to the square of the cell size Δ:

$$R(\Delta) = R_0 + C \Delta^2$$

Here $R_0$ is the exact value and $C$ is a constant.

![The computed value approaches the exact value on a straight line](figures/grid_error.png)

Each case is computed with Δ and with Δ/2. The difference of the two results is $\tfrac{3}{4} C \Delta^2$. The error of the finer result is $\tfrac{1}{4} C \Delta^2$, which is one third of the difference.

If an edge lies between two grid points, this estimate can be much too small or much too large.

## 4. What does the agent do?

An agent is a loop. The language model asks for a tool, which is a Python function. The program runs it and sends the result back.

![The loop between the language model and the program](figures/agent_loop.png)

- The model has no memory, so each request contains all earlier messages.
- An error also goes back as text, and the model can correct its input.
- The answer is a tool call as well. It has fixed fields, so a program can check it.

## 5. What made the tools better?

Three changes, measured together with gpt-oss-20b:

- The layers are now two plain lists. Before, they were a list of records, and the model got the field names wrong.
- The answer says what kind of number it is.
- If the model writes its answer as text and not as a tool call, the program accepts it.

![The input of the tool, before and after](figures/tool_input.png)

![Correct answers before and after](figures/tools.png)

These are the development questions, on which the tools were improved. The bar without tools was measured with the first form of the answer. In 17 of its 44 failed runs the number was right, and only the unit was wrong.

## 6. How often is the question agent right?

![Correct answers with and without the codes](figures/questions.png)

The 95 % interval shows how much the result would change with other questions of the same kind. Draw 30 times at random from the 30 questions, with repetition, and compute the success rate. Repeat this 10 000 times. The interval holds the middle 95 % of the results (bootstrap). Whole questions are drawn, because the three runs of one question are not independent.

![Distribution of the success rate for gpt-oss-20b with the codes](figures/interval.png)

## 7. When do both codes agree and the answer is still wrong?

When the agent gives both codes the same wrong input. Here every layer should be a quarter of the wavelength inside the material. The agent forgot to divide by the refractive index.

![Both codes get the same wrong thickness](figures/same_wrong_input.png)

## 8. How does the repair agent work?

It works on a copy of the project. It reads, changes one place and runs the tests again.

![The repair agent works on a copy and hands over a patch](figures/repair_agent.png)

Its tools refuse to write outside the source folder. But the tests run code that the model has changed, so the agent should run in a container, without passwords or keys.

In the GitLab pipeline a failure in `test_codes.py` starts the repair agent, if a model server is set. This was not tried yet.

![The two pipeline files. GitHub: build, test, speed, Docker image. GitLab: test and speed; after a failed test the repair agent proposes a patch](figures/pipeline.png)

## 9. When does a repair count as correct?

If the code has a fault, the repair must pass two checks: the tests, and hidden numbers. The hidden numbers are results of the original code for inputs that the agent never saw. They exist only in this evaluation.

![Two checks: the tests and the hidden numbers](figures/judge.png)

If the test is wrong, the agent must change nothing and name the test as the fault.

Why the second check is needed: the C++ code must write

$$T = \frac{n_\text{right}}{n_\text{left}} |t|^2$$

Here $t$ is the transmitted amplitude, and $n_\text{left}$, $n_\text{right}$ are the refractive indices on the two sides. In two runs the agent wrote $n_\text{right} |t|^2$. All tests passed, because they check $T$ only for $n_\text{left} = 1$. A hidden number with $n_\text{left} = 1.7$ showed the error.

## 10. How fast are the codes?

An update is one grid cell in one time step.

![Speed of the Python code on one processor core](figures/speed.png)

With few cells, most of the time goes into the Python calls. With a million cells the data probably no longer fits into the fast memory (cache) of the processor. This was not measured.
