#!/usr/bin/env bash
# SWE-bench Verified on RedHatAI/Ergo-NVFP4 against an already-running vLLM server.
#
# What this measures: the 500 instances of SWE-bench Verified (HF princeton-nlp/SWE-bench_Verified,
# revision pinned by inspect_evals 0.20.0), solved agentically with inspect_evals's default ReAct
# agent (python, bash_session, text_editor, submit; 210 s tool timeout), no internet. The official
# swebench harness grades FAIL_TO_PASS and PASS_TO_PASS tests. The Amazon Ergo model card reports
# DeepSWE / FrontierSWE / Terminal-Bench 4.0 but not SWE-bench Verified.
#
# -T image_name_template selects the official SWE-bench images (Docker Hub, built with the current
# swebench harness, which removes the remote, deletes tags newer than the base commit and prunes
# unreachable objects). inspect_evals' default Epoch AI images (ghcr.io) keep every release tag of
# the project, so the reference fix of an instance can be read offline (see README).
#
# Sampling params come from RedHatAI/Ergo-NVFP4's generation_config.json (temperature 1.0, top_p 0.99),
# matching the card's recommended sampling (identical to the Ergo base model's). It sets no top_k,
# min_p, presence_penalty or repetition_penalty, so vLLM's defaults apply (top_k disabled).
# Thinking is always on for Ergo (fixed effort; the model has no effort levels), so no
# --reasoning-effort is sent — nothing to set on either side.
# --max-tokens is per turn; 65536 leaves room for many turns inside the 1,048,576-token context
# (compaction will realistically never trigger for SWE-bench histories).
# --message-limit 200 (about 100 agent turns; the package default of 30 cuts samples off after
# about 13 turns), as in the other SWE-bench Verified dirs; --time-limit 14400 caps wall time per
# sample as a runaway guard.
# --sandbox-prebuilt: all 500 official images are cached locally; never contact the registry
# (Docker Hub rate-limits unauthenticated pulls, and inspect's compose would hit the registry even
# for cached images -- see local_env_notes.md).
# --max-sandboxes equals --max-connections, sized to the TP8 KV pool read from serve.log (~90k
# tokens of KV per in-flight sample).
# -M client_timeout raises Inspect's HTTP timeout (default 600s) for long reasoning turns.
# --fail-on-error 0.1 aborts only if >10% of samples hit infrastructure errors.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/Ergo-NVFP4}"
PORT="${PORT:-8000}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/swe_bench \
  -T image_name_template='swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest' \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 0.99 \
  --max-tokens "${MAX_TOKENS:-65536}" \
  --message-limit "${MESSAGE_LIMIT:-200}" \
  --max-connections "${MAX_CONNECTIONS:-64}" \
  --max-sandboxes "${MAX_SANDBOXES:-64}" \
  --sandbox-prebuilt \
  --time-limit "${TIME_LIMIT:-14400}" \
  --fail-on-error 0.1 \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
