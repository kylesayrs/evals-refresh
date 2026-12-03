#!/usr/bin/env bash
# gpqa-diamond on RedHatAI/gpt-oss-120b-essential against an already-running vLLM server (PORT).
# Sampling: the checkpoint's generation_config.json sets no sampling keys (do_sample only), so vLLM's defaults apply (temperature 1.0, top_p 1.0 — also OpenAI's recommendation for gpt-oss), sent explicitly per request.

set -euo pipefail

# What this measures: GPQA-Diamond (Idavidrein/gpqa, diamond split, 198 questions, revision pinned
# by inspect_evals 0.20.0), inspect_evals's multiple-choice solver. 1 epoch.
# Sampling params come from the model's generation config (see header note); answers must end with
# ANSWER: <LETTER> on the last line (unparsed answers count as wrong in the headline score).
# -M client_timeout raises Inspect's HTTP timeout (default 600s) so long generations are not cut
# off and retried from scratch.
MODEL="${MODEL:-RedHatAI/gpt-oss-120b-essential}"
PORT="${PORT:-8007}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/gpqa_diamond \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 1.0 --reasoning-effort high \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
