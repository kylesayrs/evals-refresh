# RedHatAI/Ergo-NVFP4 — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, Idavidrein/gpqa diamonds split, revision pinned by inspect_evals 0.20.0) |
| Category | knowledge-and-reasoning (subclass: science / graduate-level QA) |
| Exec tier | `none` — plain generation, no sandbox |
| vLLM recipe | https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&strategy=single_node_tep&preset=b300_tp8 (family recipe; no NVFP4 variant exists — see the protocol note) |

**Protocol note.** RedHatAI/Ergo-NVFP4 is a compressed-tensors mixed-precision quant
(NVFP4 W4A4 routed experts, FP8-block W8A8 attention + shared experts, BF16 remainder) of
Amazon-FMR/Ergo-bf16 published 2026-12-14, days after the model's vLLM support landed. No
recipes.vllm.ai entry covers it (the family recipe's variants are MXFP4 / MXFP8 / BF16 /
MXFP4-ROCm), and the model card's own vLLM section says the checkpoint "has not yet been
validated in vLLM" — so serve.sh follows the family recipe's b300 single-node preset that
served the MXFP4 and MXFP8 siblings, with the NVFP4-specific deviations its header lists
(vLLM's own fused-MoE NVFP4 dispatch instead of `deep_gemm_mega_moe`, plus a four-file
Ergo loading patch on the nightly, recorded in server_requirements.txt). The Amazon Ergo
model card reports no GPQA-Diamond number (its suite is agentic-coding: DeepSWE,
FrontierSWE, Terminal-Bench 4.0, FMR-Bench) and the NVFP4 card says "Evaluation results
are pending" — no card anchor for this task. Sampling follows the card /
`generation_config.json` (temperature 1.0, top_p 0.99, identical to the Ergo base model's;
no top_k is set, so vLLM applies its default of disabled). Thinking is always on for Ergo
with a fixed reasoning effort — the model has no effort levels or chat-template thinking
kwargs — so nothing is set on either side. 3 epochs (avg@3, `--epochs-reducer mean`) were
run at the user's request, matching the siblings; results report the per-epoch scores next
to the mean.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here
  (parallelism, context, KV dtype, parsers, engines), following the Ergo family recipe's
  b300 single-node preset (TP8 × DP1 with expert parallel, FP8 KV except the sliding-window
  layers, DSpark speculative decoding with the released `Amazon-FMR/Ergo-dspark` draft,
  FlashInfer attention, async scheduling). One replica across all 8 GPUs keeps each
  sample's history on one prefix cache. Deviations forced by the engine and by the
  checkpoint's quantization are documented in the file's comment header (Python frontend,
  no batch-sharded sampling, trtllm attention forced off, no `--moe-backend
  deep_gemm_mega_moe`, `--disable-flashinfer-autotune`).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs avg@3, sampling, max tokens, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — freeze of the vLLM and Inspect
  venvs that produced the results below, with the host and the Ergo-NVFP4 loading patch in
  the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.

## Run

### Setup (once per host)

```bash
# server: the vLLM nightly (Ergo is not in a release; 0.35.0rc1.dev879 at run time), CUDA 13
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly   # brings flashinfer-python + ninja
# then apply the four-file Ergo-NVFP4 loading patch from server_requirements.txt's header

# checkpoints into the local HF cache (598 GiB NVFP4 + 6.5 GB draft; at run time the repo was
# private and did not ship `tokenizer.model`, which vLLM's Python Ergo tokenizer needs, so the
# runs served from a symlink dir adding the Amazon-FMR/Ergo copy, as local_orchestrator.sh's
# MODEL_PATH shows; the repo went public and gained `tokenizer.model` on 2026-12-15, so a plain
# download now suffices):
hf download RedHatAI/Ergo-NVFP4 && hf download Amazon-FMR/Ergo-dspark

# client: Inspect + inspect_evals (pinned; the SWE-bench scorer needs swebench < 5)
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt   # or: pip install "inspect-ai==0.3.263" "inspect-evals[gpqa_diamond]==0.20.0" "openai==3.14.0"
```

GPQA-Diamond (Idavidrein/gpqa) is a gated dataset: export `HF_TOKEN` in your shell
(never in the repo) after accepting the dataset terms once.

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5       # smoke test; read the samples first
./local_orchestrator.sh                          # full run (EPOCHS=3 by default here, avg@3)
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.99 (generation_config.json; no top_k set anywhere, so vLLM's
default of disabled applies), max_tokens=65536, max_connections=128, client_timeout=7200,
no reasoning effort (Ergo has fixed always-on thinking), TP=8 DP=1 with DSpark
speculative decoding (mean acceptance ~3.8 at 64-batch decode), epochs=3 (avg@3,
--epochs-reducer mean)`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (avg@3, sample errors as failures) | **0.901** (535 of 594 sample-passes) |
| stderr | 0.019 (inspect, per-question binomial); 0.019 clustered per-question over the 3 passes |
| per-epoch accuracy (epoch 1 / 2 / 3) | 0.909 / 0.879 / 0.914 (180, 174, 181 of 198) |
| samples | 594 (198 questions × 3 epochs) |
| sample errors | 0 |
| truncated at max_tokens (65,536) | 10 sample-passes; counted as failures |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 302 | 7,899 | 7,686 |
| median | — | 3,000 | — |
| max | 2,360 | 65,536 | — |

Output tokens are 97% reasoning (4.57M of 4.69M over the run): Ergo always reasons, with
a heavy tail (median 3.0k, mean 7.9k) — the same profile as the MXFP4/MXFP8 siblings.
Total run time 1:15:28 on 8x B200 (one TP8 replica with the Amazon-FMR/Ergo-dspark
draft; GPQA ran concurrently with MMLU-Pro against the same server, sharing its decode
throughput). The NVFP4 checkpoint leaves the largest KV pool of the three variants
(19.47M tokens; weights 77.75 GiB per GPU vs ~123-146 GB for the siblings), but its
routed experts run on FlashInfer's trtllm_fp4_block_scale_moe kernel with autotuning
disabled (see serve.sh), so per-step decode is slower than the siblings' DeepGEMM
mega-MoE path (~2,000 tok/s aggregate at 64 streams vs ~5,000 for MXFP4). For comparison
under the same harness (this repo, avg@3): Amazon-FMR/Ergo (MXFP4) 0.909 (540/594),
Amazon-FMR/Ergo-mxfp8 0.907 (539/594) — the NVFP4 quant lands within ~0.5 joint
stderrs of both.

## Patches for upstream

None for the task packages. The vLLM-side Ergo-NVFP4 loading patch this dir needs on
top of the nightly (compressed-tensors NVFP4 experts in the MoEExpertPacker stacked
layout, the config-target name mapping, and the decomposed-backend requirement for
Ergo's route-finalizing hook) is described in full in `server_requirements.txt`'s header and upstreamed as draft PR
[vllm-project/vllm#74510](https://github.com/vllm-project/vllm/pull/74510), which applies
the name mapping through vLLM's `SupportsQuant` interface (mapped config verified identical
to this dir's explicit-call variant). The HF repo was missing `tokenizer.model` at run time (the SentencePiece file vLLM's Python Ergo
tokenizer requires; `tokenizer.json` alone is not enough) — served through a
symlink dir that adds the Amazon-FMR/Ergo copy after verifying vocab, added tokens and
chat template are identical; the file was uploaded to the repo on 2026-12-15.
