# Qwen/Qwen3.5-9B — MathVista

| | |
|---|---|
| Task | `inspect_evals/mathvista` (1,000 problems, testmini split, `AI4Math/MathVista`) |
| Category | multimodal (subclass: vision-reasoning) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3.5-9B |

Each problem is sent with its image (the model's vision encoder is served, not capped out);
multi-choice items are scored by `ANSWER: <letter>`, free-form ones by `ANSWER: <line>` against
the target. Thinking on. Dataset pinned at revision `2b6ad69445`.

This is the unquantized (BF16) reference run for the
[RedHatAI/Qwen3.5-9B-NVFP4](../../RedHatAI_Qwen3.5-9B-NVFP4/multimodal/mathvista) comparison:
harness, sampling, limits and concurrency are identical to that model's dir, so the two scores are
directly comparable. The Qwen3.5-9B card reports "Mathvista(mini)" 85.7 on the same testmini split;
this run's 0.856 matches it. The card's separate MathVision row (78.9) is a *different benchmark*,
not run here.

The checkpoint carries no `generation_config.json` (and the NVFP4 sibling's has no sampling
values), so the card's thinking-mode recommendation is the sampling source: temperature 1.0,
top_p 0.95, top_k 20, min_p 0.0, **presence_penalty 1.5**, repetition_penalty 1.0 (min_p and
repetition_penalty are vLLM's defaults). Inspect's vllm provider does not forward `--top-k` and
there is no server-side top_k default, so top_k=20 is delivered per request through `extra_body`
in `assets/generate_config.json`.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  reasoning parser, thinking on by default), taken from the official recipe; the full multimodal
  stack is served (MathVista sends images).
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
# server: vLLM nightly with Qwen3.5 support (see server_requirements.txt's header for the
# exact tree that produced the results)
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
| accuracy | 0.856 (856 of 1,000) |
| stderr | 0.011 |
| samples | 1,000 (1 epoch) |
| truncated (stop_reason=max_tokens) | 2 |
| unparsed answers | 0 |
| sample errors | 0 |

The 2 truncated samples (thinking ran to the 81,920-token cap) score as failures above.
NVFP4 sibling (same protocol): 0.838 — recovery 97.9%. Card (Qwen's protocol, testmini): 85.7.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 349 | 4,036 | 3,783 |
| median | 280 | 1,565 | 1,314 |
| max | 1,180 | 81,920 | 81,920 |

Input tokens include the image tokens. Reasoning dominates the output (94%); the distribution is
heavy-tailed (median 1,314 vs max 81,920). Total run time about 11 min on 1x B200
(128 concurrent samples).

## Patches for upstream

None.
