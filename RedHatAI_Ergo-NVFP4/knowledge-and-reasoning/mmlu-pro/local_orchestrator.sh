#!/usr/bin/env bash
# Local glue, specific to one server: venvs, GPUs, serve in background, eval, tear down.
# Treat this as a template and adapt paths/GPUs to your own environment.
# This run uses all 8 B200s: one TP=8 x DP=1 replica — the family recipe's single-node Blackwell
# preset (RedHatAI/Ergo-NVFP4 has no recipe entry of its own; see serve.sh). A single replica also
# keeps one coherent prefix cache, which multi-turn agent histories need (DP would route each turn
# to a random replica). The GPUs were used with the user's explicit authorization
# (never `chg release` on this host without a fresh `chg status`: it releases more than asked).
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PORT="${PORT:-8000}"
export MODEL="${MODEL:-RedHatAI/Ergo-NVFP4}"
# The checkpoint is served from a local serve dir of symlinks into the HF cache
# (hf download RedHatAI/Ergo-NVFP4 — private repo, RedHatAI org token — then
# hf download Amazon-FMR/Ergo-dspark for the DSpark draft, both into $HF_HUB_CACHE;
# snapshot 71827232, 33 shards, 598 GiB mixed-precision NVFP4/FP8). The repo does
# not ship the SentencePiece `tokenizer.model` that vLLM's Python Ergo tokenizer
# requires (only `tokenizer.json`); the serve dir adds it as a symlink to the
# Amazon-FMR/Ergo snapshot's copy (vocab, added tokens and chat template verified
# identical). /data is subject to external cleanup: re-download before restarting
# a server; the model only needs to exist on disk at server start.
export MODEL_PATH="${MODEL_PATH:-/home/kylesayrs/serve-dirs/ergo-nvfp4}"
export TP="${TP:-8}" DP="${DP:-1}"
# Where the eval client resolves cached HF datasets and the server resolves the DSpark draft
# (matches this host's login-shell default).
export HF_HUB_CACHE="${HF_HUB_CACHE:-/data/kylesayrs/hub}"
# 598 GiB checkpoint load + torch.compile + CUDA-graph capture + FlashInfer JIT can exceed
# vLLM's default 600 s engine start-up budget.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
# The server must not touch the Hub: it loads the snapshot directly and resolves the draft from
# the cache (offline also keeps DP workers from 429ing if DP is ever raised). The client below
# gets online mode back, per the MRCR lesson in local_env_notes.md.
export HF_HUB_OFFLINE=1
mkdir -p logs

# vLLM server venv: the nightly wheel with the Ergo integration + this checkpoint's two-file
# loading patch (see server_requirements.txt for the exact diff).
source /home/kylesayrs/vllm-ergo/.venv/bin/activate
setsid ./serve.sh > logs/serve.log 2>&1 &
SERVE_PID=$!
# The readiness check also verifies the served model's identity, so a foreign server on this
# shared host cannot answer for ours.
until curl -sf "http://localhost:${PORT}/health" >/dev/null && curl -sf "http://localhost:${PORT}/v1/models" | grep -q "\"${MODEL}\""; do
  # give up if the server died during startup (e.g. a GPU was busy), instead of polling forever
  kill -0 $SERVE_PID 2>/dev/null || { echo "vLLM server exited before becoming healthy, see logs/serve.log" >&2; exit 1; }
  sleep 10
done

source /home/kylesayrs/.venvs/glm-inspect-swebench/bin/activate
unset HF_HUB_OFFLINE   # the Inspect client must reach the Hub for dataset metadata
./run_eval.sh "$@"

# vLLM ignores SIGTERM and its workers survive the launcher: kill the whole process group and
# wait until the GPUs are actually free, so the GPUs cannot be double-allocated.
kill -9 -- -$SERVE_PID 2>/dev/null || kill -9 $SERVE_PID 2>/dev/null
for i in $(seq 60); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES}" | awk '{s+=$1} END {print s+0}')
  [ "$USED" -lt 100 ] && break
  sleep 5
done
[ "$USED" -lt 100 ] || echo "WARNING: GPUs ${CUDA_VISIBLE_DEVICES} still hold ${USED} MiB after teardown" >&2
