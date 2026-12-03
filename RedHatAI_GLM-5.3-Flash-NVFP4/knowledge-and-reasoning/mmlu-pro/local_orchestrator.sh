#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# GPUs 3,7 are held for these evals with `chg reserve --gpu-ids 3,7 --duration 24h --note
# "GLM-5.3-Flash-NVFP4 knowledge/reasoning evals (opencode)"`; check `chg status` before running.
export CUDA_VISIBLE_DEVICES=3,7
export PORT="${PORT:-8000}"
export MODEL="${MODEL:-RedHatAI/GLM-5.3-Flash-NVFP4}"
# Current hub revision (4756632d); its weight blobs are identical to the 18d55bf revision this
# model's agentic dirs ran (only README/LICENSE changed on the hub).
export MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--RedHatAI--GLM-5.3-Flash-NVFP4/snapshots/4756632d3fdf88095feaa87974d41354b2afdca4}"
# Where the eval client resolves cached HF datasets (matches this host's login-shell default).
export HF_HUB_CACHE="${HF_HUB_CACHE:-/data/kylesayrs/hub}"
# The first start of a new engine config (TP=2 here) can exceed vLLM's 600 s default start-up
# budget (torch.compile + per-size TileLang recompiles + CUDA-graph capture + flashinfer cubin
# JIT download); the recipe itself exports VLLM_ENGINE_READY_TIMEOUT_S=3600.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
mkdir -p logs

# vLLM server venv: an editable install of the /home/kylesayrs/vllm checkout (tree at commit
# 8c0d2b8424 at serve time; see server_requirements.txt's header). The checkout is shared with
# other sessions and its HEAD moves, so the commit that served a run is recorded from
# `git -C /home/kylesayrs/vllm reflog`, not from the engine's version line.
source /home/kylesayrs/vllm/env/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
# The readiness check also verifies the served model's identity, so a foreign server on this
# shared host's port 8000 cannot answer for ours.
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
