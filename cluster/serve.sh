# Start one open model with vLLM on this node.   Use: source cluster/serve.sh; serve gpt-oss-20b 8101 0
# The server listens on 127.0.0.1 only, so nobody outside the node can reach it.
# SIM_HOME is the folder made by setup.sbatch (Python environment, container image, model files).

declare -A SERVER  # process number of the server on each port

serve() {  # name, port, GPU numbers
  local name=$1 port=$2 gpus=$3 path options
  case $name in
    gpt-oss-20b)
      path=$(ls -d "$SIM_HOME"/models/hub/models--openai--gpt-oss-20b/snapshots/*/ | head -1)
      options=(--tool-call-parser openai --max-model-len 131072) ;;
    qwen4-35b)
      path=$(ls -d "$SIM_HOME"/models/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*/ | head -1)
      # --trust-remote-code: the model brings its own Python files that build the prompt. They were read before use,
      # the download is pinned to one revision, and the container sees the model files read-only and an empty home folder.
      options=(--trust-remote-code --tool-call-parser qwen4 --reasoning-parser qwen4 --tensor-parallel-size 2 --max-model-len 131072) ;;
    *) echo "unknown model $name"; return 1 ;;
  esac
  CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=${TMPDIR:-/tmp}/vllm-$port VLLM_NO_USAGE_STATS=1 \
    apptainer exec --nv --no-mount cwd --home "$(mktemp -d)":/home/vllm --pwd /tmp --bind "$SIM_HOME/models:$SIM_HOME/models:ro" "$SIM_HOME/runtime/vllm-0.36.0.sif" \
    vllm serve "$path" --served-model-name "$name" --host 127.0.0.1 --port "$port" --enable-auto-tool-choice \
    --gpu-memory-utilization 0.90 "${options[@]}" > "$SIM_HOME/logs/server-$name-${SLURM_JOB_ID:-0}.log" 2>&1 &
  SERVER[$port]=$!
  echo "$name starts on port $port"
}

wait_for() {  # port: returns when the model answers, fails if the server has stopped or after 20 minutes
  for _ in $(seq 240); do
    curl -sf "http://127.0.0.1:$1/health" > /dev/null && return 0
    kill -0 "${SERVER[$1]}" 2> /dev/null || { echo "the server on port $1 has stopped, see its log file"; return 1; }
    sleep 5
  done
  echo "the server on port $1 did not start"; return 1
}
