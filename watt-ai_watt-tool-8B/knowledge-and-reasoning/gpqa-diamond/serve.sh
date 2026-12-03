#!/usr/bin/env bash
# Serve watt-ai/watt-tool-8B with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--watt-ai--watt-tool-8B/snapshots/e966e34a21f2cb17a6c3e8bc2209a2faed9268fb (pins the revision).
# Recipe: the base family's recipe (meta-llama/Llama-3.1-8B-Instruct, single-GPU TP=1); the BF16 base needs none of the FP8 variant's extra flags (https://recipes.vllm.ai/meta-llama/Llama-3.1-8B-Instruct)
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-watt-ai/watt-tool-8B}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--watt-ai--watt-tool-8B/snapshots/e966e34a21f2cb17a6c3e8bc2209a2faed9268fb}"
PORT="${PORT:-8013}"
TP="${TP:-1}"
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --tool-call-parser llama3_json \
  --enable-auto-tool-choice \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
