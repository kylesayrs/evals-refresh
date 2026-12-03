#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# GPU 5 is held for these evals with `chg reserve --gpu-ids 5 --note "Qwen3.5-9B BF16
# knowledge/reasoning evals (opencode)"`; check `chg status` before running.
export CUDA_VISIBLE_DEVICES=5
export PORT="${PORT:-8000}"
export MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
# Where the eval client resolves cached HF datasets (matches this host's login-shell default).
export HF_HUB_CACHE="${HF_HUB_CACHE:-/data/kylesayrs/hub}"
# First start of a new engine config can exceed vLLM's 600 s default start-up budget.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
mkdir -p logs

source /home/kylesayrs/vllm/.venv/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
until curl -sf "http://localhost:${PORT}/health" >/dev/null; do
  # give up if the server died during startup (e.g. a GPU was busy), instead of polling forever
  kill -0 $SERVE_PID 2>/dev/null || { echo "vLLM server exited before becoming healthy, see logs/serve.log" >&2; exit 1; }
  sleep 10
done

source /home/kylesayrs/.venvs/glm-inspect-swebench/bin/activate
./run_eval.sh "$@"

# vLLM ignores SIGTERM and its workers survive the launcher: kill the whole process group and
# wait until the GPU is actually free, so the chg reservation cannot be double-allocated.
kill -9 -- -$SERVE_PID 2>/dev/null || kill -9 $SERVE_PID 2>/dev/null
for i in $(seq 60); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES}" | tr -d ' ')
  [ "$USED" -lt 100 ] && break
  sleep 5
done
[ "$USED" -lt 100 ] || echo "WARNING: GPU ${CUDA_VISIBLE_DEVICES} still holds ${USED} MiB after teardown" >&2
