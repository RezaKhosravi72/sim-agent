#!/bin/bash
# The tests of the pipeline, and the check of the 18 repair cases. No model, no GPU.
# Submit from the project folder:  SIM_HOME=... sbatch -p <cpu partition> cluster/tests.sbatch
#SBATCH --job-name=sim-agent-tests --cpus-per-task=20 --mem=48G --time=00:15:00
set -euo pipefail
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PATH=$SIM_HOME/runtime/env/bin:$PATH
python -m pytest -q -p no:cacheprovider
python -m evals.repair.run --solver-repo "$SIM_HOME/fdtd1d" --check --parallel 18
