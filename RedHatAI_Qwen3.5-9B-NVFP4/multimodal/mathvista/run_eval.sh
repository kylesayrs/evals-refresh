#!/usr/bin/env bash
# MathVista (testmini split, 1000 samples) on RedHatAI/Qwen3.5-9B-NVFP4 against an already-running
# vLLM server. The model card reports "Mathvista(mini)" on the same split, so the number is
# comparable; the card's MathVision row is a different benchmark (see the README's protocol note).
# Sampling params are the Qwen3.5 card's thinking-mode recommendation (temperature=1.0, top_p=0.95,
# top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0): this checkpoint's
# generation_config.json carries no sampling values (only eos_token_id), so the card is the source.
# Inspect's vllm provider does not forward --top-k, and the checkpoint's generation_config.json
# provides no server-side top_k default either (unlike other Qwen checkpoints), so top_k=20 is
# delivered per request through assets/generate_config.json's extra_body. min_p=0.0 and
# repetition_penalty=1.0 are vLLM's defaults. max_tokens 81920 follows the card's recommendation
# for benchmarking on highly complex problems (math).
# Thinking is the chat-template kwarg enable_thinking (Qwen3.5 has no effort levels), set per
# request via assets/generate_config.json and as the server default in serve.sh.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take longer
# than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/Qwen3.5-9B-NVFP4}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/mathvista \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 \
  --generate-config "$(dirname "$0")/assets/generate_config.json" \
  --max-tokens "${MAX_TOKENS:-81920}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
