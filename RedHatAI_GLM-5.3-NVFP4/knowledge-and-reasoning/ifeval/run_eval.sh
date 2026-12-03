#!/usr/bin/env bash
# IFEval on RedHatAI/GLM-5.3-NVFP4 against an already-running vLLM server.
# What this measures: the 541 prompts of google/IFEval (revision pinned by inspect_evals 0.20.0),
# plain generate() solver, deterministic instruction-checking scorer (no judge model;
# instruction_following_eval, the josejg fork of Google's checker). 3 epochs (avg@3) matching the
# RedHatAI/GLM-5.3-NVFP4 card's three-seed protocol; the card's number (prompt-level strict,
# lighteval) is indicative only. The headline metric here is prompt_level_strict.
# Sampling params: temperature 1.0 is the checkpoint's generation_config.json value; the RedHatAI
# export's generation_config.json keeps only temperature, so top_p 0.95 is taken from the base
# zai-org/GLM-5.3's generation_config.json and sent per request (same situation as
# RedHatAI/GLM-5.3-Flash-NVFP4). Neither config sets top_k, so vLLM's default applies.
# --reasoning-effort is forwarded by Inspect as the OpenAI `reasoning_effort` field; the GLM-5.3
# chat template resolves it to "max" (the highest of its levels), mirroring the server default.
# max_tokens 65536 matches this model's GPQA dir: IFEval traces are short, but the cap must stay
# far above the p99 of reasoning lengths so the token-length statistics are not censored.
# -M client_timeout raises Inspect's HTTP timeout (default 600s): long reasoning traces take
# longer than 10 min to generate and would otherwise be cut off and retried from scratch forever.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/GLM-5.3-NVFP4}"
PORT="${PORT:-8001}"
EPOCHS="${EPOCHS:-3}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/ifeval \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 \
  --reasoning-effort max \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-128}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
