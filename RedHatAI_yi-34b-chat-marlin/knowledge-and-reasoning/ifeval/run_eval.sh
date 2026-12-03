#!/usr/bin/env bash
# ifeval on RedHatAI/yi-34b-chat-marlin against an already-running vLLM server (PORT).
# Sampling: from the base 01-ai/Yi-34B-Chat generation_config.json (temperature 0.6, top_p 0.8; the quant repo ships no generation_config.json).

set -euo pipefail

# What this measures: IFEval (google/IFEval, 541 prompts, revision pinned by inspect_evals 0.20.0),
# plain generate() solver, deterministic instruction-checking scorer (no judge model;
# instruction_following_eval, the josejg fork of Google's checker). 1 epoch. The headline metric
# is prompt_level_strict.
MODEL="${MODEL:-RedHatAI/yi-34b-chat-marlin}"
PORT="${PORT:-8002}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/ifeval \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 0.6 --top-p 0.8 \
  --max-tokens "${MAX_TOKENS:-1536}" \
  --max-connections "${MAX_CONNECTIONS:-48}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
