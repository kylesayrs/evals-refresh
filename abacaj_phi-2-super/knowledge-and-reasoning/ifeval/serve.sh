#!/usr/bin/env bash
# Serve abacaj/phi-2-super with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--abacaj--phi-2-super/snapshots/2d6482f24447855e463fcefc40572505607e5693 (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint; the flags are the minimal serving set (TP, served name, native 2048 context), matching the quant arm's serving
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-abacaj/phi-2-super}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--abacaj--phi-2-super/snapshots/2d6482f24447855e463fcefc40572505607e5693}"
PORT="${PORT:-8014}"
TP="${TP:-1}"
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --tool-call-parser llama3_json \
  --enable-auto-tool-choice \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
