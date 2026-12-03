#!/usr/bin/env bash
# swe-bench-verified on RedHatAI/gpt-oss-120b-essential against an already-running vLLM server (PORT).
# Sampling: the checkpoint's generation_config.json sets no sampling keys (do_sample only), so vLLM's defaults apply (temperature 1.0, top_p 1.0 — also OpenAI's recommendation for gpt-oss), sent explicitly per request.

set -euo pipefail

# What this measures: the 500 instances of SWE-bench Verified (HF princeton-nlp/SWE-bench_Verified,
# revision pinned by inspect_evals 0.20.0), solved agentically with inspect_evals's default ReAct
# agent (python, bash_session, text_editor; 210 s tool timeout), no internet. The official swebench
# harness grades FAIL_TO_PASS and PASS_TO_PASS tests. 1 epoch (pass@1).
# -T image_name_template selects the official SWE-bench images (Docker Hub, built with the current
# swebench harness, which removes the remote, deletes tags newer than the base commit and prunes
# unreachable objects) — see AGENTS.md section 11; inspect_evals' default Epoch AI images keep every
# release tag, so the reference fix of an instance can be read offline.
# --sandbox-prebuilt treats the sandbox images as prebuilt (all 500 official images are cached on
# this host; Docker Hub rate-limits unauthenticated pulls and compose's registry check counts).
# --max-tokens is per turn; --message-limit 200; --time-limit 14400 caps wall time per sample as a
# runaway guard. --max-sandboxes equals --max-connections: Inspect holds one container per in-flight
# sample. --fail-on-error (default 0.1) aborts only if >10% of samples hit infrastructure errors;
# models whose context window is smaller than some task prompts run with FAIL_ON_ERROR=1 because
# their context-overflow errors are the model's own limitation and count as failures in the
# all-samples headline, not as a reason to abort the run.
MODEL="${MODEL:-RedHatAI/gpt-oss-120b-essential}"
PORT="${PORT:-8007}"
EPOCHS="${EPOCHS:-1}"
LOG_DIR="${LOG_DIR:-./logs}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-local}"

inspect eval inspect_evals/swe_bench \
  -T image_name_template='swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest' \
  --model "vllm/${MODEL}" \
  --epochs "$EPOCHS" --epochs-reducer mean \
  --temperature 1.0 --top-p 1.0 --reasoning-effort high \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --message-limit "${MESSAGE_LIMIT:-200}" \
  --max-connections "${MAX_CONNECTIONS:-24}" \
  --max-sandboxes "${MAX_SANDBOXES:-24}" \
  --time-limit "${TIME_LIMIT:-14400}" \
  --sandbox-prebuilt \
  --fail-on-error "${FAIL_ON_ERROR:-0.1}" \
  -M client_timeout=7200 \
  --log-dir "$LOG_DIR" \
  "$@"
