# RedHatAI/Qwen3.5-9B-NVFP4 — MMLU-Pro

| | |
|---|---|
| Task | `inspect_evals/mmlu_pro` (12,032 questions, 0-shot, `TIGER-Lab/MMLU-Pro` test) |
| Category | knowledge-and-reasoning (subclass: knowledge-recall) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3.5-9B (no RedHatAI-specific recipe exists; the NVFP4 checkpoint runs the base recipe's flags through the compressed-tensors W4A4 path) |

0-shot (the package default), thinking on, `choice()` scorer with `ANSWER: <letter>` parsing. The
Qwen3.5-9B card reports MMLU-Pro 82.5 (protocol unspecified); the number below is single-shot
pass@1 on the NVFP4 (W4A4) checkpoint with this scaffold, so it is approximately, not strictly,
comparable.

This checkpoint's `generation_config.json` carries no sampling values (only `eos_token_id`), so the
card's thinking-mode recommendation is the sampling source: temperature 1.0, top_p 0.95, top_k 20,
min_p 0.0, **presence_penalty 1.5**, repetition_penalty 1.0 (min_p and repetition_penalty are
vLLM's defaults). Inspect's vllm provider does not forward `--top-k` and the checkpoint provides no
server-side top_k default, so top_k=20 is delivered per request through `extra_body` in
`assets/generate_config.json`.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  reasoning parser, thinking on by default), taken from the official recipe of the base model; the
  multimodal encoder is capped out (`--limit-mm-per-prompt '{"image": 0}'`) for this text-only task.
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling params, max tokens, concurrency, thinking on per request).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.
- `assets/generate_config.json` — thinking on and top_k=20 per request
  (`extra_body`: `chat_template_kwargs.enable_thinking`, `top_k`; Qwen3.5 has no
  reasoning-effort levels).

## Run

### Setup (once per host)

```bash
# server: vLLM nightly with the Qwen3.5 and compressed-tensors W4A4 NVFP4 support (see
# server_requirements.txt's header for the exact tree that produced the results)
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly

# client: Inspect
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt          # or: pip install "inspect-evals==0.20.0" openai
```

The checkpoint resolves from the HF cache (nothing gated). The dataset is fetched on first use
(nothing gated; anonymous downloads are rate-limited, so pre-fetch or set `HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=32768, max_connections=128, client_timeout=7200, epochs=1,
extra_body={'top_k': 20, 'chat_template_kwargs': {'enable_thinking': True}}`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy | 0.810 (9,741 of 12,032) |
| stderr | 0.004 |
| samples | 12,032 (1 epoch) |
| truncated (stop_reason=max_tokens) | 18 |
| unparsed answers | 19 |
| sample errors | 0 |

The unparsed answers are the 18 truncated samples (thinking ran to the 32,768-token cap) plus one
response without a parseable `ANSWER:` line; all count as failures above. BF16 reference (same protocol, `Qwen/Qwen3.5-9B` dir): 0.829 —
recovery 97.7%. Card (Qwen's protocol): 82.5.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 266 | 5,383 | 4,786 |
| median | 233 | 4,025 | 3,451 |
| max | 1,725 | 32,768 | 32,768 |

Reasoning dominates the output (89%). Total run time about 1 h 23 min on 1x B200
(128 concurrent samples, ~13k output tok/s).

## Patches for upstream

None.
