#!/usr/bin/env bash
# Serve RedHatAI/phi-2-super-marlin with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/converted/phi-2-super-marlin (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint or its base (abacaj/phi-2-super / microsoft/phi-2); the flags are the minimal serving set (TP, served name, native 2048 context). The GPTQ int4 g128 Marlin repack loads through vLLM's gptq_marlin path automatically.
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-RedHatAI/phi-2-super-marlin}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/converted/phi-2-super-marlin}"
PORT="${PORT:-8004}"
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
