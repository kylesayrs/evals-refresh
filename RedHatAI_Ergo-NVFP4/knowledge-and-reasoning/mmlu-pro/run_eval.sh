#!/usr/bin/env bash
# MMLU-Pro on RedHatAI/Ergo-NVFP4 against an already-running vLLM server, 0-shot CoT (the package
# default of inspect_evals/mmlu_pro: fewshot=0, choice() scorer).
#
# What this measures: the 12,032 questions of MMLU-Pro (TIGER-Lab/MMLU-Pro, revision pinned by
# inspect_evals 0.20.0), 10 choices over 14 subjects, 0-shot with the package's chain-of-thought
# multiple-choice prompt (`ANSWER: $LETTER`).
#
# Sampling params come from RedHatAI/Ergo-NVFP4's generation_config.json (temperature 1.0, top_p 0.99),
# matching the card's recommended sampling (identical to the Ergo base model's). It sets no top_k,
# min_p, presence_penalty or repetition_penalty, so vLLM's defaults apply (top_k disabled).
# Thinking is always on for Ergo (fixed effort; the model has no effort levels), so no
# --reasoning-effort is sent — nothing to set on either side.
# --max-tokens 32768 follows this repo's mmlu-pro convention across models; Ergo always reasons,
# so truncations are counted in the README.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take longer
# than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/Ergo-NVFP4}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/mmlu_pro \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.99 \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
