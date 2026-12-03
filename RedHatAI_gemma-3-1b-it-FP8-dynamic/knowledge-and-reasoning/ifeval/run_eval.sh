#!/usr/bin/env bash
# ifeval on RedHatAI/gemma-3-1b-it-FP8-dynamic against an already-running vLLM server (PORT).
# Sampling: from the checkpoint's generation_config.json (top_p 0.95, top_k 64, no temperature key, so vLLM's default 1.0 applies); top_k is enforced by the vLLM server default, which Inspect's vllm provider cannot override (it drops --top-k from requests).

set -euo pipefail

# What this measures: IFEval (google/IFEval, 541 prompts, revision pinned by inspect_evals 0.20.0),
# plain generate() solver, deterministic instruction-checking scorer (no judge model;
# instruction_following_eval, the josejg fork of Google's checker). 1 epoch. The headline metric
# is prompt_level_strict.
MODEL="${MODEL:-RedHatAI/gemma-3-1b-it-FP8-dynamic}"
PORT="${PORT:-8021}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/ifeval \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 \
  --max-tokens "${MAX_TOKENS:-4096}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
