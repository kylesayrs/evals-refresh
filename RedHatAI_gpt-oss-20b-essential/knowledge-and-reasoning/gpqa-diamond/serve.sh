#!/usr/bin/env bash
# Serve RedHatAI/gpt-oss-20b-essential with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--RedHatAI--gpt-oss-20b-essential/snapshots/a53e3e8d217162e98deddb9380adb873437eecfa (pins the revision).
# Recipe: the official recipe's Blackwell single-GPU command (TP=1, --tool-call-parser openai, --enable-auto-tool-choice); the FlashInfer TRTLLM MXFP4 MoE path is selected automatically on Blackwell in this vLLM. Reasoning is parsed natively (the openai_gptoss parser is applied by model-type default in this vLLM); reasoning_effort defaults to high server-side and is sent per request (https://recipes.vllm.ai/openai/gpt-oss-20b)
# Thinking is on at the model's highest effort (high): the harmony template's reasoning_effort
# kwarg is set server-side via --default-chat-template-kwargs and per request in run_eval.sh
# (--reasoning-effort high, forwarded by Inspect as the OpenAI reasoning_effort field).

set -euo pipefail

MODEL="${MODEL:-RedHatAI/gpt-oss-20b-essential}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--RedHatAI--gpt-oss-20b-essential/snapshots/a53e3e8d217162e98deddb9380adb873437eecfa}"
PORT="${PORT:-8005}"
TP="${TP:-1}"
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --tool-call-parser openai \
  --enable-auto-tool-choice \
  --default-chat-template-kwargs '{"reasoning_effort": "high"}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
