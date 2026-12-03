#!/usr/bin/env bash
# Serve RedHatAI/watt-tool-8B-FP8-dynamic with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--RedHatAI--watt-tool-8B-FP8-dynamic/snapshots/2e1f7f2f473184f399ed08a0b9d2cc34650fafe5 (pins the revision).
# Recipe: the base family's recipe (meta-llama/Llama-3.1-8B-Instruct, single-GPU TP=1); its RedHatAI FP8-dynamic variant adds --kv-cache-dtype fp8, carried over here for this compressed-tensors FP8-dynamic checkpoint of a Llama-3.1-8B finetune (https://recipes.vllm.ai/meta-llama/Llama-3.1-8B-Instruct)
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-RedHatAI/watt-tool-8B-FP8-dynamic}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--RedHatAI--watt-tool-8B-FP8-dynamic/snapshots/2e1f7f2f473184f399ed08a0b9d2cc34650fafe5}"
PORT="${PORT:-8003}"
TP="${TP:-1}"
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --kv-cache-dtype \
  fp8 \
  --tool-call-parser llama3_json \
  --enable-auto-tool-choice \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
