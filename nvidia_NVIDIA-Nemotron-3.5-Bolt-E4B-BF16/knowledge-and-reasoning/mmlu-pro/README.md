# nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 0-shot, `TIGER-Lab/MMLU-Pro` test) |
| Category | knowledge-and-reasoning (subclass: knowledge-recall) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | none exists; flags follow the model card's official vLLM quick-start (https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) |

This is the unquantized base of RedHatAI/NVIDIA-Nemotron-3.5-Bolt-E4B-NVFP4 (NVIDIA's post-training
of google/gemma-4-E4B-it; 8B total / 4B effective, Gemma-4 hybrid sliding/full attention with vision
and audio towers), run as the BF16 reference for that quant under an identical protocol — same
harness, serving stack, sampling, limits and GPU — so the recovery figure in the quant's README is
a controlled like-for-like comparison.

0-shot (the package default), thinking on, `choice()` scorer with `ANSWER: <letter>` parsing. The
model card reports a different benchmark suite (instruction following, tool use, long context) and
no MMLU-Pro number, so there is no card anchor; the number below is single-shot pass@1 with this
scaffold.

Sampling comes from the checkpoint's `generation_config.json` (temperature 1.0, top_p 0.95,
top_k 64), which matches the card's recommendation for both thinking modes. Inspect's vllm
provider drops `--top-k` from the request; the value that applies is the server default vLLM takes
from the same `generation_config.json` (logged at start-up), so no `extra_body` top_k is needed.
Thinking is the chat-template kwarg `enable_thinking` (Nemotron-3.5-Bolt has no effort levels;
the template's default is off), set as the server default in `serve.sh` and per request via
`assets/generate_config.json`.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  reasoning parser, thinking on by default), taken from the model card's vLLM quick-start; the
  multimodal encoders are capped out (`--limit-mm-per-prompt '{"image": 0, "video": 0, "audio": 0}'`)
  for this text-only task.
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling params, max tokens, concurrency, thinking on per request).
- `server_requirements.txt` / `client_requirements.txt` — package pins of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.
- `assets/generate_config.json` — thinking on per request
  (`extra_body.chat_template_kwargs.enable_thinking`).

## Run

### Setup (once per host)

```bash
# server: vLLM with Gemma-4 support (see server_requirements.txt's header for the exact
# tree that produced the results)
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly

# client: Inspect
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt          # or: pip install "inspect-evals==0.20.0" openai
```

The checkpoint is `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (ungated); these runs served the
local HF-cache copy through `MODEL_PATH` in `local_orchestrator.sh`. The dataset is fetched on
first use (nothing gated; anonymous downloads are rate-limited, so pre-fetch or set `HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, top_k=64, max_tokens=32768, max_connections=64, client_timeout=7200, epochs=1,
extra_body={'chat_template_kwargs': {'enable_thinking': True}}`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy | 0.713 (8,579 of 12,032) |
| stderr | 0.004 |
| samples | 12,032 (1 epoch) |
| truncated (stop_reason=max_tokens) | 0 |
| unparsed answers | 2 |
| sample errors | 0 |

The 2 responses without a parseable `ANSWER: <letter>` line score as failures above.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 276 | 1,632 | 1,200 |
| median | 244 | 1,136 | 774 |
| max | 1,738 | 13,484 | 12,155 |

Reasoning is 74% of the generated tokens. Total run time 31 min 55 s on 1x B200
(64 concurrent samples, ~10k output tok/s).

NVFP4 quant (same protocol, `RedHatAI_NVIDIA-Nemotron-3.5-Bolt-E4B-NVFP4` dir): 0.677 —
recovery 94.9% (~8 joint stderrs below the BF16 reference).

## Patches for upstream

None.
