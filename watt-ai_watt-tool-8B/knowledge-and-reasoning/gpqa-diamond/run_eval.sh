#!/usr/bin/env bash
# gpqa-diamond on watt-ai/watt-tool-8B against an already-running vLLM server (PORT).
# Sampling: watt-ai/watt-tool-8B ships no generation_config.json; both arms use the meta-llama/Llama-3.1-8B-Instruct family defaults (temperature 0.6, top_p 0.9) for a like-for-like comparison.

set -euo pipefail

# What this measures: GPQA-Diamond (Idavidrein/gpqa, diamond split, 198 questions, revision pinned
# by inspect_evals 0.20.0), inspect_evals's multiple-choice solver. 1 epoch.
# Sampling params come from the model's generation config (see header note); answers must end with
# ANSWER: <LETTER> on the last line (unparsed answers count as wrong in the headline score).
# -M client_timeout raises Inspect's HTTP timeout (default 600s) so long generations are not cut
# off and retried from scratch.
MODEL="${MODEL:-watt-ai/watt-tool-8B}"
PORT="${PORT:-8013}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 0.6 --top-p 0.9 \
  --max-tokens "${MAX_TOKENS:-8192}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
