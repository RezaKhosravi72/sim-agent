#!/bin/bash
# Once: Python environment, container image with vLLM, two open models (about 90 GB in all).
# Submit from the project folder:  SIM_HOME=/path/with/space sbatch -p <cpu partition> cluster/setup.sbatch
#SBATCH --job-name=sim-agent-setup --cpus-per-task=8 --mem=64G --time=04:00:00
set -euo pipefail
mkdir -p "$SIM_HOME"/{runtime,models,logs,results}
export APPTAINER_CACHEDIR=/tmp/apptainer-$USER APPTAINER_TMPDIR=/tmp HF_HOME=$SIM_HOME/models

"${PYTHON:-python3}" -m venv "$SIM_HOME/runtime/env"      # PYTHON: path of a Python 3.11 or newer
"$SIM_HOME/runtime/env/bin/pip" install -q -e ".[dev]" scipy huggingface_hub
git clone https://github.com/RezaKhosravi72/fdtd1d.git "$SIM_HOME/fdtd1d"
git -C "$SIM_HOME/fdtd1d" checkout -q e81caa47d97307f76ee95a1e010c0f1c2f0c5c6c  # the version of the stored runs

apptainer pull "$SIM_HOME/runtime/vllm-0.36.0.sif" docker://vllm/vllm-openai:v0.36.0 &
image=$!
hf() { "$SIM_HOME/runtime/env/bin/hf" download "$@" --quiet; }
hf openai/gpt-oss-20b --exclude "original/*" --exclude "metal/*"
hf Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
wait "$image"
