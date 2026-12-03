#!/usr/bin/env bash
# Serve RedHatAI/gemma-3-1b-it-FP8-dynamic with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--RedHatAI--gemma-3-1b-it-FP8-dynamic/snapshots/df6ff8cca8312dffaf8040de762b4047266e0046 (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint or its google/gemma-3-1b-it base; the flags are the minimal serving set (TP=1, served name, native 32k context) — the FP8-dynamic compressed-tensors checkpoint loads natively on B200
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-RedHatAI/gemma-3-1b-it-FP8-dynamic}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--RedHatAI--gemma-3-1b-it-FP8-dynamic/snapshots/df6ff8cca8312dffaf8040de762b4047266e0046}"
PORT="${PORT:-8021}"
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
