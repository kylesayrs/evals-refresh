#!/usr/bin/env bash
# AIME 2025 on RedHatAI/GLM-5.3-NVFP4 against an already-running vLLM server.
# What this measures: the 30 problems of AIME 2025 (math-ai/aime25, revision pinned by
# inspect_evals 0.20.0), 0-shot, thinking on, aime_solver ("ANSWER: $ANSWER" last line) with the
# aime scorer (boxed-answer extraction + numeric equivalence). 8 epochs (avg@8) matching the
# RedHatAI/GLM-5.3-NVFP4 card's eight-seed protocol for AIME and the repo's aime-2026 convention
# (30 problems only); the card's number (lighteval) is indicative only.
# Sampling params: temperature 1.0 is the checkpoint's generation_config.json value; the RedHatAI
# export's generation_config.json keeps only temperature, so top_p 0.95 is taken from the base
# zai-org/GLM-5.3's generation_config.json and sent per request (same situation as
# RedHatAI/GLM-5.3-Flash-NVFP4). Neither config sets top_k, so vLLM's default applies.
# --reasoning-effort is forwarded by Inspect as the OpenAI `reasoning_effort` field; the GLM-5.3
# chat template resolves it to "max" (the highest of its levels), mirroring the server default.
# max_tokens 131072 matches the repo's aime-2026 dirs: AIME reasoning traces are among the
# longest a model produces, and the cap must stay far above the p99 so token-length statistics
# are not censored; it stays strictly below the 262144-token served window.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take
# longer than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/GLM-5.3-NVFP4}"
PORT="${PORT:-8001}"
EPOCHS="${EPOCHS:-8}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/aime2025 \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 \
  --reasoning-effort max \
  --max-tokens "${MAX_TOKENS:-131072}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
