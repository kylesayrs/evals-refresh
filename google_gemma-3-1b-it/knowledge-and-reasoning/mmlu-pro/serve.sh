#!/usr/bin/env bash
# Serve google/gemma-3-1b-it with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752 (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint or its FP8-dynamic quant; the flags are the minimal serving set (TP=1, served name, native 32k context) — the BF16 Gemma-3 text model loads natively
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-google/gemma-3-1b-it}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752}"
PORT="${PORT:-8022}"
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
