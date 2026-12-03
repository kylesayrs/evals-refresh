#!/usr/bin/env bash
# ifeval on RedHatAI/zephyr-7b-beta-marlin against an already-running vLLM server (PORT).
# Sampling: neither the checkpoint nor HuggingFaceH4/zephyr-7b-beta's generation_config.json carries sampling keys, so vLLM's defaults apply (temperature 1.0, top_p 1.0), sent explicitly per request.

set -euo pipefail

# What this measures: IFEval (google/IFEval, 541 prompts, revision pinned by inspect_evals 0.20.0),
# plain generate() solver, deterministic instruction-checking scorer (no judge model;
# instruction_following_eval, the josejg fork of Google's checker). 1 epoch. The headline metric
# is prompt_level_strict.
MODEL="${MODEL:-RedHatAI/zephyr-7b-beta-marlin}"
PORT="${PORT:-8001}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/ifeval \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 1.0 \
  --max-tokens "${MAX_TOKENS:-4096}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
