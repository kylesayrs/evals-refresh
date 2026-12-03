#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# GPUs 1,3,6,7 of this host (8x B200), reserved for this study; check `chg status`/`nvidia-smi`
# before running. One TP=4 replica (the RedHatAI card's own topology for this checkpoint). The
# study's parallel lam0.5 arm runs on GPUs 0,2,4,5 port 8000; this baseline server uses port 8001.
# The four eval tasks (gpqa-diamond, ifeval, aime-2025, swe-bench-verified) share this one
# server: run each task dir's run_eval.sh against it (PORT defaults to 8001) instead of starting
# a server per task.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,3,6,7}"
export PORT="${PORT:-8001}"
export MODEL="${MODEL:-RedHatAI/GLM-5.3-NVFP4}"
# The unpenalized base checkpoint, served from the HF-cache snapshot (see serve.sh's header);
# baseline arm of the reasoning-penalty study (the lam0.5 arm lives under
# reasoning_penalty_GLM-5.3-NVFP4-lam0.5/).
export MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--RedHatAI--GLM-5.3-NVFP4/snapshots/9b1a6f7729651313d6ca1178200f7a32d7d6f641}"
# Where the eval client resolves cached HF datasets (matches this host's login-shell default).
export HF_HUB_CACHE="${HF_HUB_CACHE:-/data/kylesayrs/hub}"
# First start of a new engine config can exceed vLLM's 600 s default start-up budget
# (torch.compile + DSA TileLang recompiles + CUDA-graph capture + MTP).
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
mkdir -p logs

# vLLM server venv: an editable install of the /home/kylesayrs/vllm checkout. The checkout is
# shared with other sessions and its HEAD moves, so the commit that served a run is recorded
# from `git -C /home/kylesayrs/vllm reflog`, not from the engine's version line; see
# server_requirements.txt's header.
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

# Inspect eval client venv for this study: the sibling dirs' inspect_evals 0.20.0 pins plus the
# ifeval checker (instruction_following_eval, a git-only dependency).
source /home/kylesayrs/.venvs/glm53-penalty-inspect/bin/activate
# SWE-bench Verified needs Docker: this host runs the rootful system Docker on the default socket
# /var/run/docker.sock (docker group access; do NOT set DOCKER_HOST — the rootless setup in
# local_env_notes.md is for other hosts). The 500 official swebench/sweb.eval.* images are cached.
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
