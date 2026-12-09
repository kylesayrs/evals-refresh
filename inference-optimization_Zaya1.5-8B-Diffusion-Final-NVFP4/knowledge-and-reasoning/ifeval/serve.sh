#!/usr/bin/env bash
# Serve inference-optimization/Zaya1.5-8B-Diffusion-Final-NVFP4 with vLLM.
# Checkpoint: local HF-cache snapshot /data/kylesayrs/hub/models--inference-optimization--Zaya1.5-8B-Diffusion-Final-NVFP4/snapshots/9eabb77bc806471a1ab4bc29b026b45f3022b142 (pins the revision; its
# generation_config.json / tokenizer_config.json were synced to the base checkpoint on
# 2026-12-08, see the README's protocol note).
# Recipe: none exists - no recipes.vllm.ai entry and no vLLM quick-start on any Zaya1.5 card
# (the staging repo ships no README) - so plain vLLM defaults for this NVFP4 (W4A4 tensor-group-16 weights, expanded-imatrix observer; activations static-minmax)
# checkpoint at TP=1 on one B200, plus this repo's thinking rule: the chat template's
# enable_thinking kwarg set true server-side.
# Reasoning is parsed by the zaya engine parser (Qwen3-style think-block grammar); the model
# has no effort levels. The zaya tool parser and auto tool choice are on: a model's five task
# dirs share one identical server, and bfcl sends tools (the knowledge tasks send none).
# No speculative decoding: vLLM has no spec-decode path for ZAYA1 (the checkpoint's tidar
# draft heads are not loaded).
set -euo pipefail

MODEL="${MODEL:-inference-optimization/Zaya1.5-8B-Diffusion-Final-NVFP4}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/hub/models--inference-optimization--Zaya1.5-8B-Diffusion-Final-NVFP4/snapshots/9eabb77bc806471a1ab4bc29b026b45f3022b142}"
PORT="${PORT:-8020}"
TP="${TP:-1}"
DP="${DP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --reasoning-parser zaya \
  --enable-auto-tool-choice --tool-call-parser zaya \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
