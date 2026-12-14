# Amazon-FMR/Ergo-mxfp8 — GPQA-Diamond

| | |
|---|---|
| Task | `inspect_evals/gpqa_diamond` (198 questions, Idavidrein/gpqa diamonds split, revision pinned by inspect_evals 0.20.0) |
| Category | knowledge-and-reasoning (subclass: science / graduate-level QA) |
| Exec tier | `none` — plain generation, no sandbox |
| vLLM recipe | https://recipes.vllm.ai/Amazon-FMR/Ergo?variant=mxfp8&hardware=b300&strategy=single_node_tep&preset=b300_tp8 |

**Protocol note.** The Amazon Ergo model card reports no GPQA-Diamond number (its suite is
agentic-coding: DeepSWE, FrontierSWE, Terminal-Bench 4.0, FMR-Bench), and it warns to "expect
lower relative scores on general knowledge and scientific reasoning benchmarks" — there is no
card anchor for this task. Sampling follows the card / `generation_config.json`
(temperature 1.0, top_p 0.99; no top_k is set, so vLLM applies its default of disabled).
Thinking is always on for Ergo with a fixed reasoning effort — the model has no effort levels
or chat-template thinking kwargs — so nothing is set on either side. 3 epochs (avg@3,
`--epochs-reducer mean`) were run at the user's request; results report the per-epoch scores
next to the mean.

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
  (task, epochs avg@3, sampling, max tokens, concurrency).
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

# checkpoints into the local HF cache (~1.17 TB MXFP8 + 6.5 GB draft):
hf download Amazon-FMR/Ergo-mxfp8 && hf download Amazon-FMR/Ergo-dspark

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

`temperature=1.0, top_p=0.99 (generation_config.json; no top_k set anywhere, so vLLM's default
of disabled applies), max_tokens=65536, max_connections=128, client_timeout=7200, no reasoning
effort (Ergo has fixed always-on thinking), TP=8 DP=1 with DSpark speculative decoding,
epochs=3 (avg@3, --epochs-reducer mean)`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy (avg@3, sample errors as failures) | **0.907** (539 of 594 sample-passes) |
| stderr | 0.018 (inspect, per-question binomial); 0.018 clustered per-question over the 3 passes |
| per-epoch accuracy (epoch 1 / 2 / 3) | 0.914 / 0.899 / 0.909 (181, 178, 180 of 198) |
| samples | 594 (198 questions × 3 epochs) |
| sample errors | 0 |
| truncated at max_tokens (65,536) | 10 sample-passes; counted as failures |

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 302 | 8,287 | 8,071 |
| median | 274 | 2,990 | — |
| max | 2,360 | 65,536 | — |

Output tokens are 97% reasoning (4.79M of 4.92M over the run): Ergo always reasons, with a
heavy tail (median 3.0k, mean 8.3k). Total run time 0:36:19 on 8x B200 (one TP8 replica with
the Amazon-FMR/Ergo-dspark draft; GPQA ran concurrently with MMLU-Pro against the same server,
sharing its decode throughput). The MXFP8 checkpoint leaves a much smaller KV pool than the
MXFP4 one (2.89M tokens vs ~15M; ~146 GB of weights per GPU), so the server reports
~2.75x max concurrency at the full 1M window — ample at 128 concurrent knowledge-task streams.
For comparison under the same harness (this repo, avg@3 for Ergo-MXFP4): Amazon-FMR/Ergo (MXFP4)
0.909 (540/594), GLM-5.3-Flash-NVFP4 0.914 (1 epoch), Qwen3.6-35B-A3B 0.833 (1 epoch).

## Patches for upstream

None.
