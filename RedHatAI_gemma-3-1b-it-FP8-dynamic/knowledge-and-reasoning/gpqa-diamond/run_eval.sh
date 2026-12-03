#!/usr/bin/env bash
# gpqa-diamond on RedHatAI/gemma-3-1b-it-FP8-dynamic against an already-running vLLM server (PORT).
# Sampling: from the checkpoint's generation_config.json (top_p 0.95, top_k 64, no temperature key, so vLLM's default 1.0 applies); top_k is enforced by the vLLM server default, which Inspect's vllm provider cannot override (it drops --top-k from requests).

set -euo pipefail

# What this measures: GPQA-Diamond (Idavidrein/gpqa, diamond split, 198 questions, revision pinned
# by inspect_evals 0.20.0), inspect_evals's multiple-choice solver. 1 epoch.
# Sampling params come from the model's generation config (see header note); answers must end with
# ANSWER: <LETTER> on the last line (unparsed answers count as wrong in the headline score).
# -M client_timeout raises Inspect's HTTP timeout (default 600s) so long generations are not cut
# off and retried from scratch.
MODEL="${MODEL:-RedHatAI/gemma-3-1b-it-FP8-dynamic}"
PORT="${PORT:-8021}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.95 \
  --max-tokens "${MAX_TOKENS:-8192}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
