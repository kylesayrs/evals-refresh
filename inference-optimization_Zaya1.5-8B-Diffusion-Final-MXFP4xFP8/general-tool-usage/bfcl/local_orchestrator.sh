#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# GPU 2 of this host (8x B200) is held for these evals with `chg reserve`; check
# `chg status` before running. A model's task dirs share one server: while it is up,
# the other tasks' run_eval.sh can be pointed at the same PORT.
# bfcl client venv: neuralmagic/inspect_evals fork branch
# fix/bfcl-multi-turn-scorer-short-trajectories (see README Patches), pinned to the same
# inspect-ai 0.3.263 / openai 3.14.0 as the knowledge-task venvs.

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PORT="${PORT:-8020}"
export MODEL="${MODEL:-inference-optimization/Zaya1.5-8B-Diffusion-Final-MXFP4xFP8}"
export MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--inference-optimization--Zaya1.5-8B-Diffusion-Final-MXFP4xFP8/snapshots/34c6fced1be666363965dfa048a9e13561e9016f}"
# Where the eval client resolves cached HF datasets (matches this host's login-shell default).
export HF_HUB_CACHE="${HF_HUB_CACHE:-/data/kylesayrs/hub}"
# First start of a new engine config can exceed vLLM's 600 s default start-up budget.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
mkdir -p logs

source /home/kylesayrs/vllm/env/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
# The readiness check also verifies the served model's identity, so a foreign server on this
# shared host's port cannot answer for ours.
until curl -sf "http://localhost:${PORT}/health" >/dev/null && curl -sf "http://localhost:${PORT}/v1/models" | grep -q "${MODEL}"; do
  kill -0 $SERVE_PID 2>/dev/null || { echo "vLLM server exited before becoming healthy, see logs/serve.log" >&2; exit 1; }
  sleep 10
done

source /home/kylesayrs/.venvs/zaya-bfcl-inspect/bin/activate
./run_eval.sh "$@"

# vLLM ignores SIGTERM and its workers survive the launcher: kill the whole process group and
# wait until the GPU is actually free, so the chg reservation cannot be double-allocated.
kill -9 -- -$SERVE_PID 2>/dev/null || kill -9 $SERVE_PID 2>/dev/null
for i in $(seq 60); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES} | tr -d ' ')
  [ "$USED" -lt 100 ] && break
  sleep 5
done
[ "$USED" -lt 100 ] || echo "WARNING: GPU ${CUDA_VISIBLE_DEVICES} still holds ${USED} MiB after teardown" >&2
