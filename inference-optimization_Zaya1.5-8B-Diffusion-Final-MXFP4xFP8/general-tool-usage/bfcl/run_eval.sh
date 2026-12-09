#!/usr/bin/env bash
# bfcl on inference-optimization/Zaya1.5-8B-Diffusion-Final-MXFP4xFP8 against an already-running vLLM server (PORT).
# Sampling: the checkpoint's generation_config.json sets no sampling keys, so vLLM's
# defaults apply (temperature 1.0, top_p 1.0), sent explicitly per request.

set -euo pipefail

# What this measures: the 4,981 samples of inspect_evals's default BFCL run (gorilla repo pinned by
# the client env's fork branch): all V1 (single-turn AST), V2 (live, user-contributed) and
# V3 (multi-turn, stateful backend) categories, minus the retired rest category and the
# format_sensitivity meta-index. Tools are given natively (FC mode) and the model's tool
# calls are matched against the ground truth AST (single-turn) or the final backend state
# (multi-turn). The V4 categories are not run: web_search needs a SerpAPI key and memory
# needs a bfcl_prereqs snapshot. --max-tokens is per turn; --time-limit caps wall time per
# sample as a runaway guard. No sandbox: --max-connections bounds in-flight samples.
# --fail-on-error 0.1 aborts only if >10% of samples hit infrastructure errors.
# Thinking is on: enable_thinking=true is sent per request via --generate-config
# assets/generate_config.json (extra_body.chat_template_kwargs), matching the server
# default in serve.sh.
MODEL="${MODEL:-inference-optimization/Zaya1.5-8B-Diffusion-Final-MXFP4xFP8}"
PORT="${PORT:-8020}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/bfcl \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 1.0 \
  --generate-config assets/generate_config.json \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --time-limit "${TIME_LIMIT:-7200}" \
  --fail-on-error 0.1 \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
