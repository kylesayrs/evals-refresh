#!/usr/bin/env bash
# GPQA-Diamond on RedHatAI/Ergo-NVFP4 against an already-running vLLM server.
#
# What this measures: the 198 questions of GPQA-Diamond (inspect_evals/gpqa_diamond, Idavidrein/gpqa
# diamonds split, revision pinned by inspect_evals 0.20.0), 0-shot chain-of-thought multiple choice
# (cot=True, the package default: the package's prompt asks for `ANSWER: $LETTER`, choices shuffled
# with the package's fixed seed). EPOCHS defaults to 3 (avg@3, --epochs-reducer mean) as requested
# for this model; report per-epoch numbers alongside the mean.
#
# Sampling params come from RedHatAI/Ergo-NVFP4's generation_config.json (temperature 1.0, top_p 0.99),
# matching the card's recommended sampling (identical to the Ergo base model's). It sets no top_k,
# min_p, presence_penalty or repetition_penalty, so vLLM's defaults apply (top_k disabled).
# Thinking is always on for Ergo (fixed effort; the model has no effort levels), so no
# --reasoning-effort is sent — nothing to set on either side.
# --max-tokens 65536 follows this repo's gpqa-diamond convention across models; the card allows up
# to 131,072 output tokens and truncations are counted in the README.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take longer
# than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/Ergo-NVFP4}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-3}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.99 \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
