#!/bin/bash
# The full evaluation of one model: 30 questions x 3 with tools, x 3 without tools, 18 repairs x 3.
# Submit from the project folder:
#   SIM_HOME=... sbatch -A <account> -p <gpu partition> --gres=gpu:a100:1 cluster/evaluate.sbatch gpt-oss-20b
#   SIM_HOME=... sbatch -A <account> -p <gpu partition> --gres=gpu:a100:2 cluster/evaluate.sbatch qwen4-35b
#SBATCH --job-name=sim-agent-eval --cpus-per-task=32 --mem=160G --time=04:00:00
set -euo pipefail
MODEL=$1; PORT=$((20000 + SLURM_JOB_ID % 10000))
source cluster/serve.sh
serve "$MODEL" "$PORT" "$CUDA_VISIBLE_DEVICES"
trap 'kill $(jobs -p)' EXIT
wait_for "$PORT"

export SIM_AGENT_BASE_URL=http://127.0.0.1:$PORT SIM_AGENT_MODEL=$MODEL
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PATH=$SIM_HOME/runtime/env/bin:$PATH
OUT=$SIM_HOME/results/$MODEL${NAME:-}
PARTS=${PARTS:-questions repairs}; REPAIR_TOKENS=${REPAIR_TOKENS:-16000}      # optional, set them in front of sbatch
# one after the other, so that the measured seconds of one part do not depend on the other parts
if [[ $PARTS == *questions* ]]; then
  python -m evals.run_questions --tasks final --out "$OUT" --parallel 8
  python -m evals.run_questions --tasks final --out "$OUT" --parallel 8 --no-tools
fi
if [[ $PARTS == *repairs* ]]; then
  python -m evals.repair.run --solver-repo "$SIM_HOME/fdtd1d" --out "$OUT" --parallel 12 --max-tokens "$REPAIR_TOKENS"
fi
python -m evals.report "$OUT"
