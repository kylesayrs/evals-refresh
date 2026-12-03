#!/usr/bin/env bash
# Serve Qwen/Qwen3-30B-A3B (BF16) with vLLM, thinking on.
# Flags follow the official vLLM recipe of this model: https://recipes.vllm.ai/Qwen/Qwen3-30B-A3B
# (its serving options --reasoning-parser qwen3 --tool-call-parser hermes --enable-auto-tool-choice,
# and --max-num-batched-tokens 16384 --gpu-memory-utilization 0.8). The recipe's default
# configuration targets 4x Intel Arc Pro B70 (32 GB cards: TP=4, --enforce-eager,
# --no-enable-prefix-caching, --block-size 64, --max-model-len 9472); those small-card flags are
# dropped here and the native 40,960-token window is kept, as in this repo's other Qwen3-30B-A3B
# dirs. Thinking is the chat-template kwarg enable_thinking (Qwen3 has no effort levels; default
# true in the template), set here as the server default and per request in run_eval.sh.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-30B-A3B}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8000}"
TP="${TP:-2}"   # 30.5B bf16 MoE (61 GB) fits on 2x B200
DP="${DP:-1}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.8 \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
