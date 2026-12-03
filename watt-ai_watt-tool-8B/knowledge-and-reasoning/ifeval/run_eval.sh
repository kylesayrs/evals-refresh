#!/usr/bin/env bash
# ifeval on watt-ai/watt-tool-8B against an already-running vLLM server (PORT).
# Sampling: watt-ai/watt-tool-8B ships no generation_config.json; both arms use the meta-llama/Llama-3.1-8B-Instruct family defaults (temperature 0.6, top_p 0.9) for a like-for-like comparison.

set -euo pipefail

# What this measures: IFEval (google/IFEval, 541 prompts, revision pinned by inspect_evals 0.20.0),
# plain generate() solver, deterministic instruction-checking scorer (no judge model;
# instruction_following_eval, the josejg fork of Google's checker). 1 epoch. The headline metric
# is prompt_level_strict.
MODEL="${MODEL:-watt-ai/watt-tool-8B}"
PORT="${PORT:-8013}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/ifeval \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 0.6 --top-p 0.9 \
  --max-tokens "${MAX_TOKENS:-4096}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
