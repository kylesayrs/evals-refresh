#!/usr/bin/env bash
# GPQA-Diamond on RedHatAI/GLM-5.3-Flash-NVFP4 against an already-running vLLM server.
# Sampling params come from the base model's (zai-org/GLM-5.3-Flash) generation_config.json
# (temperature 1.0, top_p 0.95); the RedHatAI NVFP4 checkpoint's own generation_config.json keeps
# only temperature 1.0, so top_p 0.95 is sent per request. Neither config sets top_k, min_p,
# presence_penalty or repetition_penalty, so vLLM's defaults apply.
# GLM-5.3-Flash has thinking always on; --reasoning-effort is forwarded by Inspect as the OpenAI
# `reasoning_effort` field and the template resolves it to "max" (the highest of low/high/max, and
# the card's default for benchmark and leaderboard reproduction).
# max_tokens 65536 matches this model's agentic dirs' per-turn budget (single-turn here); the card
# uses up to 163,840 generated tokens for its hardest benchmark (HLE), so 65536 leaves headroom
# for the longest GPQA reasoning traces while staying far below the 262144-token served window.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take
# longer than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/GLM-5.3-Flash-NVFP4}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 \
  --reasoning-effort max \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
