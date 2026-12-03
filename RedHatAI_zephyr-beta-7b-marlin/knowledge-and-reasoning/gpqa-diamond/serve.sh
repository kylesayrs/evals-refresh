#!/usr/bin/env bash
# Serve RedHatAI/zephyr-beta-7b-marlin with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/converted/zephyr-beta-7b-marlin (pins the revision).
# Recipe: no recipes.vllm.ai entry exists for this checkpoint or its base; the flags are the minimal serving set (TP, served name, context cap). The GPTQ int4 Marlin repack loads through vLLM's gptq_marlin path automatically from quantization_config.
# Not a reasoning model: no reasoning parser, no thinking kwargs; the chat template is the
# checkpoint's own.

set -euo pipefail

MODEL="${MODEL:-RedHatAI/zephyr-beta-7b-marlin}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/converted/zephyr-beta-7b-marlin}"
PORT="${PORT:-8000}"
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
