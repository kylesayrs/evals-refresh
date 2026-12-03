#!/usr/bin/env bash
# Serve RedHatAI/yi-34b-chat-marlin with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/converted/yi-34b-chat-marlin (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint or its base (01-ai/Yi-34B-Chat); the flags are the minimal serving set (TP, served name, native 4096 context). The GPTQ int4 (group_size -1) Marlin repack loads through vLLM's gptq_marlin path automatically.
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-RedHatAI/yi-34b-chat-marlin}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/converted/yi-34b-chat-marlin}"
PORT="${PORT:-8002}"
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
