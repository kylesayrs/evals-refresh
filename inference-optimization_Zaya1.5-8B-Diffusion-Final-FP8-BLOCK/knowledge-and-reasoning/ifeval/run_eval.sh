#!/usr/bin/env bash
# ifeval on inference-optimization/Zaya1.5-8B-Diffusion-Final-FP8-BLOCK against an already-running vLLM server (PORT).
# Sampling: the checkpoint's generation_config.json sets no sampling keys, so vLLM's
# defaults apply (temperature 1.0, top_p 1.0), sent explicitly per request.

set -euo pipefail

# What this measures: IFEval (google/IFEVal, 541 prompts, revision pinned by inspect_evals 0.20.0),
# plain generate() solver, deterministic instruction-checking scorer (no judge model;
# instruction_following_eval, the josejg fork of Google's checker). 1 epoch. The headline
# metric is prompt_level_strict.
# Thinking is on: enable_thinking=true is sent per request via --generate-config
# assets/generate_config.json (extra_body.chat_template_kwargs), matching the server
# default in serve.sh.
MODEL="${MODEL:-inference-optimization/Zaya1.5-8B-Diffusion-Final-FP8-BLOCK}"
PORT="${PORT:-8020}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/ifeval \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 1.0 \
  --generate-config assets/generate_config.json \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
