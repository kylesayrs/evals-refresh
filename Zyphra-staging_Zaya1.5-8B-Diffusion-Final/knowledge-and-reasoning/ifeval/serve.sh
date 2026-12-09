#!/usr/bin/env bash
# Serve Zyphra-staging/Zaya1.5-8B-Diffusion-Final with vLLM.
# Checkpoint: /data/kylesayrs/zaya_serve/Zaya1.5-8B-Diffusion-Final — symlinks to the
# Zyphra-staging/Zaya1.5-8B-Diffusion-Final HF-cache snapshot
# b1ce0c202341bd75a12ebf64cf9a92388ce58562 minus draft-heads.safetensors. That file's three
# tidar tensors (diffusion_markov_head.w1/w2, diffusion_output_layer.weight) are declared in
# the checkpoint's own index but no vLLM can load them (ZayaForCausalLM has no spec-decode
# path -> KeyError at weight load); the serve dir's index drops those entries. The three
# quant checkpoints ship no draft heads, so all four models run the identical AR path.
# Recipe: none exists - no recipes.vllm.ai entry and no vLLM quick-start on any Zaya1.5 card
# (the staging repo ships no README) - so plain vLLM defaults for this BF16
# checkpoint at TP=1 on one B200, plus this repo's thinking rule: the chat template's
# enable_thinking kwarg set true server-side.
# Reasoning is parsed by the zaya engine parser (Qwen3-style think-block grammar); the model
# has no effort levels. The zaya tool parser and auto tool choice are on: a model's five task
# dirs share one identical server, and bfcl sends tools (the knowledge tasks send none).
# No speculative decoding: vLLM has no spec-decode path for ZAYA1 (the checkpoint's tidar
# draft heads are not loaded).
set -euo pipefail

MODEL="${MODEL:-Zyphra-staging/Zaya1.5-8B-Diffusion-Final}"
MODEL_PATH="${MODEL_PATH:-/data/kylesayrs/zaya_serve/Zaya1.5-8B-Diffusion-Final}"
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
