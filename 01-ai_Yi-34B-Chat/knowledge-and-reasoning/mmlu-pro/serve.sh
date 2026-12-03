#!/usr/bin/env bash
# Serve 01-ai/Yi-34B-Chat with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--01-ai--Yi-34B-Chat/snapshots/cf02cb50f2a03dead2fe205766a1c5598a90bf80 (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint; the flags are the minimal serving set (TP, served name, native 4096 context), matching the quant arm's serving
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-01-ai/Yi-34B-Chat}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--01-ai--Yi-34B-Chat/snapshots/cf02cb50f2a03dead2fe205766a1c5598a90bf80}"
PORT="${PORT:-8012}"
TP="${TP:-1}"
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --tool-call-parser llama3_json \
  --enable-auto-tool-choice \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
