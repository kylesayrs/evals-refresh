#!/usr/bin/env bash
# GPQA-Diamond on nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 against an
# already-running vLLM server.
# Sampling params come from the checkpoint's generation_config.json (temperature 1.0, top_p 0.95,
# top_k 64), which matches the card's recommendation for both thinking modes. Inspect's vllm
# provider drops --top-k from the request; the value that applies is the server default vLLM takes
# from the same generation_config.json (logged at start-up), so no extra_body top_k is needed.
# max_tokens 32768 keeps generation strictly below the served 65536 window (the card allows
# outputs up to 64K, but a single-sample budget above ~60k would leave no prompt headroom).
# Thinking is the chat-template kwarg enable_thinking (Nemotron-3.5-Bolt has no effort levels), set
# per request via assets/generate_config.json and as the server default in serve.sh.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take longer
# than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 --top-k 64 \
  --generate-config "$(dirname "$0")/assets/generate_config.json" \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
