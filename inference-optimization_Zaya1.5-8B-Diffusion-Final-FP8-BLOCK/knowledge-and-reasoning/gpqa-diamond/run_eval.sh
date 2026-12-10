#!/usr/bin/env bash
# gpqa-diamond on inference-optimization/Zaya1.5-8B-Diffusion-Final-FP8-BLOCK against an already-running vLLM server (PORT).
# Sampling: the checkpoint's generation_config.json sets no sampling keys, so vLLM's
# defaults apply (temperature 1.0, top_p 1.0), sent explicitly per request.

set -euo pipefail

# What this measures: GPQA-Diamond (Idavidrein/gpqa, diamond split, 198 questions, revision pinned
# by inspect_evals 0.20.0), inspect_evals's multiple-choice solver. One epoch per invocation
# (EPOCHS env); the README's avg@3 combines the original pass with a 2-epoch rerun.
# Answers must end with ANSWER: <LETTER> on the last line (unparsed answers count as wrong
# in the headline score). -M client_timeout raises Inspect's HTTP timeout (default 600s) so
# long generations are not cut off and retried from scratch.
# Thinking is on: enable_thinking=true is sent per request via --generate-config
# assets/generate_config.json (extra_body.chat_template_kwargs), matching the server
# default in serve.sh.
MODEL="${MODEL:-inference-optimization/Zaya1.5-8B-Diffusion-Final-FP8-BLOCK}"
PORT="${PORT:-8020}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 1.0 \
  --generate-config assets/generate_config.json \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
