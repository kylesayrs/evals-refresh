#!/usr/bin/env bash
# Serve RedHatAI/Ergo-NVFP4 with vLLM.
#
# No recipes.vllm.ai entry exists for this checkpoint (the family recipe at
# https://recipes.vllm.ai/Amazon-FMR/Ergo has variants default/mxfp8/bf16/
# mxfp4_rocm only), so the flags follow the family recipe's b300 single-node
# preset that served the MXFP4 and MXFP8 siblings of the same base model
# (TP8 x DP1 with expert parallel, 1M context, FP8 KV except the sliding-window
# layers, DSpark speculative decoding from the released draft, FlashInfer
# attention, async scheduling):
# https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&strategy=single_node_tep&preset=b300_tp8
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
#
# NVFP4-specific deviations from the sibling serve.sh:
# - No --moe-backend deep_gemm_mega_moe. That backend implements Ergo's pre-quantized
#   MXFP4/MXFP8 expert paths only (ErgoMegaMoE raises NotImplementedError for anything else);
#   this checkpoint stores its routed experts as compressed-tensors NVFP4 stacks
#   (`layers.N.mlp.experts.{up,down}_proj.{weight_packed,weight_scale,weight_global_scale,
#   input_global_scale}`), which vLLM dispatches itself through the fused-MoE NVFP4 oracle
#   (moe_backend=auto): FlashInfer TRT-LLM/CuteDSL nvfp4 kernels, the same W4A4 path as every
#   other compressed-tensors NVFP4 MoE in this repo. See server_requirements.txt for the
#   Ergo loading patch this checkpoint needs on top of the nightly.
# - --disable-flashinfer-autotune: the NVFP4 experts run on FlashInfer's
#   trtllm_fp4_block_scale_moe kernel, whose autotuner re-profiles its 21 shape buckets once per
#   MoE layer (~7 min x 63 layers on this 8-GPU node — the results do not dedupe across layers),
#   adding hours to startup for a throughput-only gain. The MXFP4/MXFP8 siblings never hit this:
#   their experts run on DeepGEMM (outside FlashInfer), so FlashInfer autotuning there covered
#   only attention kernels.
# - Ergo-NVFP4 is a 598 GiB mixed-precision checkpoint (NVFP4 W4A4 routed experts, FP8-block
#   W8A8 attention + shared experts, BF16 remainder): ~78 GB per GPU at TP8/EP8 on B200 183 GB.
# - Thinking is always on for Ergo (fixed reasoning effort, no chat-template kwargs exist), so
#   there is no thinking flag here; inspect_evals sends no reasoning_effort either.
set -euo pipefail

MODEL="${MODEL:-RedHatAI/Ergo-NVFP4}"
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
  --disable-flashinfer-autotune \
  --served-model-name "$MODEL" \
  --host 0.0.0.0 --port "$PORT"
