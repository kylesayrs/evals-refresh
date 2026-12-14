# Amazon-FMR/Ergo — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, TIGER-Lab/MMLU-Pro, revision pinned by inspect_evals 0.20.0) |
| Category | knowledge-and-reasoning (subclass: multitask knowledge) |
| Exec tier | `none` — plain generation, no sandbox |
| vLLM recipe | https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&strategy=single_node_tep&preset=b300_tp8 |

**Protocol note.** The Amazon Ergo model card reports no MMLU-Pro number (its suite is
agentic-coding: DeepSWE, FrontierSWE, Terminal-Bench 4.0, FMR-Bench), and it warns to "expect
lower relative scores on general knowledge and scientific reasoning benchmarks" — there is no
card anchor for this task. Sampling follows the card / `generation_config.json`
(temperature 1.0, top_p 0.99; no top_k is set, so vLLM applies its default of disabled).
Thinking is always on for Ergo with a fixed reasoning effort — the model has no effort levels
or chat-template thinking kwargs — so nothing is set on either side. One epoch (pass@1),
the repo default for the 12k-sample task.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  context, KV dtype, parsers, engines), taken verbatim from the model's official vLLM recipe
  (b300 single-node preset: TP8 × DP1 with expert parallel, FP8 KV except sliding-window layers,
  DSpark speculative decoding with the released `Amazon-FMR/Ergo-dspark` draft, FlashInfer
  attention, async scheduling). Deviations forced by the engine: the recipe's dedicated docker
  image carries the Rust frontend, its `--draft-kv-pool` flag, the
  `flashinfer_balanced_decode` / `flash_attn_balanced_decode` attention-config keys and
  `--enable-batch-sharded-sampling`, none of which work on the vLLM nightly wheel (main's
  validator misses the sharded-sampling + speculative-decoding combination, and the first
  sampling RPC hangs the engine), so this serve uses the Python frontend and omits exactly
  those (see the file's comment header).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling, max tokens, concurrency).
- `server_requirements.txt` / `client_requirements.txt` — freeze of the vLLM and Inspect venvs
  that produced the results below, with the host in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the venvs,
  sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.

## Run

### Setup (once per host)

```bash
# server: the vLLM nightly (Ergo is not in a release; 0.35.0rc1.dev879 at run time), CUDA 13
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly   # brings flashinfer-python + ninja

# checkpoints into the local HF cache (~626 GB MXFP4 + 6.5 GB draft):
hf download Amazon-FMR/Ergo && hf download Amazon-FMR/Ergo-dspark

# client: Inspect + inspect_evals (pinned; the SWE-bench scorer needs swebench < 5)
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt   # or: pip install "inspect-ai==0.3.263" "inspect-evals[mmlu_pro]==0.20.0" "openai==3.14.0"
```

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5       # smoke test; read the samples first
./local_orchestrator.sh                          # full run (1 epoch, pass@1)
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.99 (generation_config.json; no top_k set anywhere, so vLLM's default
of disabled applies), max_tokens=32768, max_connections=128, client_timeout=7200, no reasoning
effort (Ergo has fixed always-on thinking), TP=8 DP=1 with DSpark speculative decoding,
epochs=1 (pass@1)`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (pass@1, sample errors as failures) | **0.874** (10,512 of 12,032) |
| stderr | 0.003 |
| samples | 12,032 (all questions, single pass) |
| sample errors | 0 |
| truncated at max_tokens (32,768) | 154 (1.3%; none scored correct — counted as failures) |

| tokens / sample | input | output (incl. reasoning) |
|---|---|---|
| mean | 308 | 2,441 |
| median | 276 | 696 |
| max | 1,770 | 32,768 |

Reasoning is the bulk of output (the API counts reasoning tokens inside completion tokens; on
GPQA under the same serve, 97% of output tokens were reasoning — median answers cost ~700
output tokens, the always-on thinking trace included). Total run time 2:08:12 on 8x B200 (one
TP8 replica, ~5,000 tok/s aggregate decode with the DSpark draft; the run shared the server
with GPQA's 3 epochs for its first 35 minutes). For comparison under the same harness (this
repo): Qwen3.6-35B-A3B 0.855, GLM-5.3-Flash-NVFP4 0.869.

## Patches for upstream

None.
