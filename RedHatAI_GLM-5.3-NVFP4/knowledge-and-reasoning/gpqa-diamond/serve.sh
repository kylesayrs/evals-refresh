#!/usr/bin/env bash
# Serve RedHatAI/GLM-5.3-NVFP4 (the unpenalized base checkpoint) with vLLM.
# Checkpoint: RedHatAI/GLM-5.3-NVFP4, hub snapshot 9b1a6f77 (2026-11-19), GlmMoeDsa architecture with
# NVFP4 W4A4 routed experts; lm_head and dense layers unquantized. Served from the local HF-cache
# snapshot. This is the baseline arm of the reasoning-penalty study: identical protocol to
# reasoning_penalty_GLM-5.3-NVFP4-lam0.5, whose checkpoint differs only in the lm_head rows of the
# 49 single-token overthinking ids (scaled by e^-0.5).
# Flags follow the model card's official vLLM serving command (there is no recipes.vllm.ai entry
# for this checkpoint): https://huggingface.co/RedHatAI/GLM-5.3-NVFP4 — TP=4, fp8_e4m3 KV cache,
# glm45 reasoning parser, string chat-template content format, MTP speculative decoding.
# Additions required by the repo's serving rules, not in the card command:
#   --max-model-len 262144: the DSA sparse-indexer JIT warm-up allocates ~24 GiB per GPU with the
#     checkpoint's native 1M window and OOMs (AGENTS.md section 9); 262144 matches the repo's
#     other GLM-5.3 dirs and keeps per-turn 65536 and Inspect's 90% compaction threshold sane.
#   --default-chat-template-kwargs reasoning_effort max: thinking on at the highest effort, as
#     the server default (mirrored per request in run_eval.sh).
#   --enable-auto-tool-choice --tool-call-parser glm45: tool calls for the agentic task
#     (swe-bench-verified); glm45 is the card's parser family (same glm47_moe implementation as
#     glm47 in this vLLM build).
# CUDA_HOME points flashinfer's JIT path at the CUDA toolkit (nvcc is not on PATH by default).
set -euo pipefail

MODEL="${MODEL:-RedHatAI/GLM-5.3-NVFP4}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--RedHatAI--GLM-5.3-NVFP4/snapshots/9b1a6f7729651313d6ca1178200f7a32d7d6f641}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8001}"
TP="${TP:-4}"   # the card's topology: TP=4 on 4x B200
DP="${DP:-1}"   # one replica: vLLM's prefix cache is per replica, and multi-turn agent runs
                # need every turn of a sample on one replica

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

exec vllm serve "$MODEL_PATH" \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len 262144 \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --reasoning-parser glm45 \
  --chat-template-content-format string \
  --default-chat-template-kwargs '{"reasoning_effort": "max"}' \
  --enable-auto-tool-choice --tool-call-parser glm45 \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
