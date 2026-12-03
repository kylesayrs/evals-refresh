#!/usr/bin/env bash
# Serve RedHatAI/zephyr-7b-beta-marlin with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/converted/zephyr-7b-beta-marlin (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint or its base (HuggingFaceH4/zephyr-7b-beta); the flags are the minimal serving set (TP, served name, context cap). The GPTQ int4 g128 Marlin repack loads through vLLM's gptq_marlin path automatically.
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-RedHatAI/zephyr-7b-beta-marlin}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/converted/zephyr-7b-beta-marlin}"
PORT="${PORT:-8001}"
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
