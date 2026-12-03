#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# GPUs 2,3 are held for these evals with `chg reserve --gpu-ids 2,3 --note "Qwen3-30B-A3B +
# RAZOR20 knowledge/reasoning evals (opencode)"`; check `chg status` before running.
export CUDA_VISIBLE_DEVICES=2,3
# Port 8000 is held by another session's server on this shared host, so these runs default to
# 8001; the health check also verifies the served model, so a foreign server on the port cannot
# answer for ours.
export PORT="${PORT:-8001}"
export MODEL="${MODEL:-Qwen/Qwen3-30B-A3B}"
export MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--Qwen--Qwen3-30B-A3B/snapshots/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39}"
# Where the eval client resolves cached HF datasets (matches this host's login-shell default).
export HF_HUB_CACHE="${HF_HUB_CACHE:-/data/kylesayrs/hub}"
# First start of a new engine config can exceed vLLM's 600 s default start-up budget.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
mkdir -p logs

source /home/kylesayrs/vllm/.venv/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
until curl -sf "http://localhost:${PORT}/health" >/dev/null && curl -sf "http://localhost:${PORT}/v1/models" | grep -q "\"${MODEL}\""; do
  # give up if the server died during startup (e.g. a GPU was busy), instead of polling forever
  kill -0 $SERVE_PID 2>/dev/null || { echo "vLLM server exited before becoming healthy, see logs/serve.log" >&2; exit 1; }
  sleep 10
done

source /home/kylesayrs/.venvs/glm-inspect-swebench/bin/activate
./run_eval.sh "$@"

# vLLM ignores SIGTERM and its workers survive the launcher: kill the whole process group and
# wait until the GPUs are actually free, so the chg reservation cannot be double-allocated.
kill -9 -- -$SERVE_PID 2>/dev/null || kill -9 $SERVE_PID 2>/dev/null
for i in $(seq 60); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES}" | awk '{s+=$1} END {print s+0}')
  [ "$USED" -lt 100 ] && break
  sleep 5
done
[ "$USED" -lt 100 ] || echo "WARNING: GPUs ${CUDA_VISIBLE_DEVICES} still hold ${USED} MiB after teardown" >&2
