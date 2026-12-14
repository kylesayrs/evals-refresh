#!/usr/bin/env bash
# Serve Amazon-FMR/Ergo-mxfp8 with vLLM.
# Flags follow the model's official vLLM recipe, b300 single-node preset (TP8 x DP1 with expert
# parallel, FP8 KV cache except the sliding-window layers, DSpark speculative decoding from the
# released draft, FlashInfer attention with balanced decode, async scheduling, batch-sharded
# sampling): https://recipes.vllm.ai/Amazon-FMR/Ergo?variant=mxfp8&hardware=b300&strategy=single_node_tep&preset=b300_tp8
# (source: github.com/vllm-project/vllm, recipes/models/Amazon-FMR/Ergo.yaml)
#
# Engine: the vLLM nightly (Ergo is not in a release; see server_requirements.txt for the exact
# wheel and the required nightly). The recipe's dedicated docker image
# (vllm/vllm-openai:amazon-fmr-ergo) adds the Rust frontend and its --draft-kv-pool flag plus the
# attention-config keys flashinfer_balanced_decode / flash_attn_balanced_decode, none of which
# exist in vLLM main or the nightly wheel, so this serve uses the Python frontend
# (VLLM_USE_RUST_FRONTEND=0) without them. A third forced deviation: the recipe pins
# trtllm attention on (use_trtllm_attention), but the nightly's flashinfer 0.7.6.post1
# trtllm-gen ragged prefill crashes on sm100 at scale — `tvm.error.InternalError:
# buildNdTmaDescriptor` in trtllm_batch_context_with_kv_cache on the first large batch
# (~128 requests; small batches passed), 500ing every request — so use_trtllm_attention
# is forced OFF and FlashInfer serves prefill/decode with its non-trtllm kernels.
# A second forced deviation: no --enable-batch-sharded-sampling. The nightly's validator misses
# the sharded-sampling + speculative-decoding combination, but at runtime the workers never
# answer the first sampling RPC (EngineCore dies with `TimeoutError: RPC call to sample_tokens
# timed out` ~4 min into the first decode, two workers left hung holding ~177 GB each). Sampling
# falls back to the standard TP path that every other TP8 model in this repo serves with.
# Ergo-mxfp8 is a 1.1T MXFP8 MoE (55B active): ~146 GB per GPU at TP8/EP8 on B200 183 GB
# (recipe vram_minimum_gb for the MXFP8 checkpoint on 8 GPUs is higher; experts are stored at 8 bits), leaving the KV pool.
# Thinking is always on for Ergo (fixed reasoning effort, no chat-template kwargs exist), so
# there is no thinking flag here; inspect_evals sends no reasoning_effort either.
set -euo pipefail

MODEL="${MODEL:-Amazon-FMR/Ergo-mxfp8}"
MODEL_PATH="${MODEL_PATH:-$MODEL}"   # HF id, or a local copy of the checkpoint
PORT="${PORT:-8000}"
TP="${TP:-8}"   # one replica across all 8 B200s: a coherent prefix cache for multi-turn agent histories
DP="${DP:-1}"

# Recipe env: fused all-gather row threshold for the EP experts, GEMM+RS for the BF16 remainder,
# expandable segments for the allocator. FlashInfer attention JIT needs the CUDA toolkit.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS="${VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS:-2048}"
export VLLM_ENABLE_GEMM_RS="${VLLM_ENABLE_GEMM_RS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-0}"

exec vllm serve "$MODEL_PATH" \
  --tensor-parallel-size "$TP" \
  --data-parallel-size "$DP" \
  --max-model-len 1048576 \
  --override-generation-config '{"max_new_tokens": 131072}' \
  --enable-prefix-caching \
  --async-scheduling \
  --enable-expert-parallel \
  --moe-backend deep_gemm_mega_moe \
  --attention-backend FLASHINFER \
  --kv-cache-dtype fp8 \
  --kv-cache-dtype-skip-layers sliding_window \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --enable-auto-tool-choice \
  --tool-call-parser ergo \
  --tool-strict-level function \
  --reasoning-parser ergo \
  --speculative-config '{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","num_speculative_tokens":8,"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --attention-config '{"disable_flashinfer_q_quantization":true,"use_trtllm_attention":false}' \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
