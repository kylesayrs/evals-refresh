#!/usr/bin/env bash
# ifeval on RedHatAI/watt-tool-8B-FP8-dynamic against an already-running vLLM server (PORT).
# Sampling: from the base family's generation_config.json (watt-ai/watt-tool-8B is a meta-llama/Llama-3.1-8B-Instruct finetune; temperature 0.6, top_p 0.9; the quant repo ships no generation_config.json).

set -euo pipefail

# What this measures: IFEval (google/IFEval, 541 prompts, revision pinned by inspect_evals 0.20.0),
# plain generate() solver, deterministic instruction-checking scorer (no judge model;
# instruction_following_eval, the josejg fork of Google's checker). 1 epoch. The headline metric
# is prompt_level_strict.
MODEL="${MODEL:-RedHatAI/watt-tool-8B-FP8-dynamic}"
PORT="${PORT:-8003}"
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
