#!/usr/bin/env bash
# GPQA-Diamond on Qwen/Qwen3-30B-A3B against an already-running vLLM server, 0-shot CoT
# (the package default of inspect_evals/gpqa_diamond; answer choices are shuffled with the
# package's fixed seed).
# Sampling params come from the checkpoint's generation_config.json (temp 0.6, top_p 0.95, top_k 20) -
# the Qwen3 thinking-mode values; the card warns against greedy decoding.
# Inspect's vllm provider does not forward --top-k; vLLM applies top_k=20 from the checkpoint's
# generation_config.json as the server default (logged at startup), so the effective value is the card's.
# Qwen3 has no reasoning-effort levels; thinking is the chat-template kwarg enable_thinking, set on both
# sides: as the server default in serve.sh and per request via assets/generate_config.json.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take longer
# than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-30B-A3B}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 0.6 --top-p 0.95 --top-k 20 \
  --generate-config "$(dirname "$0")/assets/generate_config.json" \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
