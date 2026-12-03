#!/usr/bin/env bash
# Serve HuggingFaceH4/zephyr-7b-beta with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--HuggingFaceH4--zephyr-7b-beta/snapshots/892b3d7a7b1cf10c7a701c60881cd93df615734c (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint; the flags are the minimal serving set (TP, served name, context cap), matching the quant arms' serving
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-HuggingFaceH4/zephyr-7b-beta}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--HuggingFaceH4--zephyr-7b-beta/snapshots/892b3d7a7b1cf10c7a701c60881cd93df615734c}"
PORT="${PORT:-8010}"
TP="${TP:-1}"
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --tool-call-parser llama3_json \
  --enable-auto-tool-choice \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
