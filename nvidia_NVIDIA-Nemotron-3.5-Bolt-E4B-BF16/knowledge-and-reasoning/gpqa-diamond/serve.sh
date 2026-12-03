#!/usr/bin/env bash
# Serve nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 with vLLM (text-only tasks: the multimodal
# encoders are capped out).
# This is the unquantized base of RedHatAI/NVIDIA-Nemotron-3.5-Bolt-E4B-NVFP4, run as the BF16
# reference for that quant's dirs under an identical protocol.
# No recipes.vllm.ai entry exists for it; the flags follow the model card's official vLLM
# quick-start (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16), with the
# checkpoint's own chat_template.jinja as the card prescribes.
# Thinking is on: Nemotron-3.5-Bolt has no reasoning-effort levels, only the chat-template kwarg
# enable_thinking (template default false), set here as the server default and per request in
# run_eval.sh.
set -euo pipefail

MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8000}"
TP="${TP:-1}"   # the ~16 GB BF16 checkpoint fits on a single GPU
DP="${DP:-1}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype auto \
  --max-model-len 65536 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 65536 \
  --chat-template "$MODEL_PATH/chat_template.jinja" \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --limit-mm-per-prompt '{"image": 0, "video": 0, "audio": 0}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
