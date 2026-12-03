# RedHatAI/Qwen3.5-9B-NVFP4 — MathVista

| | |
|---|---|
| Task | `inspect_evals/mathvista` (1,000 problems, testmini split, `AI4Math/MathVista`) |
| Category | multimodal (subclass: vision-reasoning) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3.5-9B (no RedHatAI-specific recipe exists; the NVFP4 checkpoint runs the base recipe's flags through the compressed-tensors W4A4 path) |

Each problem is sent with its image (the model's vision encoder is served, not capped out);
multi-choice items are scored by `ANSWER: <letter>`, free-form ones by `ANSWER: <line>` against
the target. Thinking on. Dataset pinned at revision `2b6ad69445`.

The Qwen3.5-9B card reports "Mathvista(mini)" 85.7 — the same testmini split, so the number below
(single-shot pass@1 on the NVFP4 W4A4 checkpoint, this scaffold) is approximately comparable. The
card's separate MathVision row (78.9) is a *different benchmark*, not run here.

This checkpoint's `generation_config.json` carries no sampling values (only `eos_token_id`), so the
card's thinking-mode recommendation is the sampling source: temperature 1.0, top_p 0.95, top_k 20,
min_p 0.0, **presence_penalty 1.5**, repetition_penalty 1.0 (min_p and repetition_penalty are
vLLM's defaults). Inspect's vllm provider does not forward `--top-k` and the checkpoint provides no
server-side top_k default, so top_k=20 is delivered per request through `extra_body` in
`assets/generate_config.json`.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  reasoning parser, thinking on by default), taken from the official recipe of the base model; the
  full multimodal stack is served (MathVista sends images).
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

# client: Inspect (mathvista additionally needs pillow)
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt          # or: pip install "inspect-evals==0.20.0" openai pillow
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

`temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=81920, max_connections=128, client_timeout=7200, epochs=1,
extra_body={'top_k': 20, 'chat_template_kwargs': {'enable_thinking': True}}`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy | 0.838 (838 of 1,000) |
| stderr | 0.012 |
| samples | 1,000 (1 epoch) |
| truncated (stop_reason=max_tokens) | 3 |
| unparsed answers | 0 |
| sample errors | 0 |

The 3 truncated samples (thinking ran to the 81,920-token cap) score as failures above. BF16
reference (same protocol, `Qwen/Qwen3.5-9B` dir): 0.856 — recovery 97.9%. Card (Qwen's protocol,
testmini): 85.7.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 349 | 3,988 | 3,777 |
| median | 280 | 1,518 | 1,325 |
| max | 1,180 | 81,920 | 81,920 |

Input tokens include the image tokens. Reasoning dominates the output (95%); the distribution is
heavy-tailed (median 1,325 vs max 81,920). Total run time about 9 min on 1x B200
(128 concurrent samples).

## Patches for upstream

None.
