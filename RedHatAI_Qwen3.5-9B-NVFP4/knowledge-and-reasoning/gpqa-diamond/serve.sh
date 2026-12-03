#!/usr/bin/env bash
# Serve RedHatAI/Qwen3.5-9B-NVFP4 with vLLM (text-only tasks: the multimodal encoder is capped out).
# Flags follow the official vLLM recipe of the base model (no RedHatAI-specific recipe exists):
# https://recipes.vllm.ai/Qwen/Qwen3.5-9B - single-GPU section (--max-model-len 262144
# --reasoning-parser qwen3) plus the default configuration's --trust-remote-code and tool parser.
# The recipe's default config exports VLLM_USE_RUST_FRONTEND=1; the python frontend is used here
# instead: it returns reasoning in `reasoning_content`, which the client's inspect-ai (0.3.263)
# parses, while the rust frontend's `reasoning` field needs inspect-ai >= 0.3.273.
# The NVFP4 checkpoint (compressed-tensors W4A4) additionally needs the Blackwell NVFP4 kernels of
# a recent vLLM nightly.
# Thinking is on: Qwen3.5 has no reasoning-effort levels, only the chat-template kwarg
# enable_thinking (default true), set here as the server default and per request in run_eval.sh.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/Qwen3.5-9B-NVFP4}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8000}"
TP="${TP:-1}"   # the ~6 GB NVFP4 checkpoint fits on a single GPU
DP="${DP:-1}"

exec vllm serve "$MODEL_PATH" \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len 262144 \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --limit-mm-per-prompt '{"image": 0}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
