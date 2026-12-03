# Qwen/Qwen3-30B-A3B — GSM8K

| | |
|---|---|
| Task | `inspect_evals/gsm8k` (1,319 problems, 10-shot CoT, `openai/gsm8k` main/test) |
| Category | knowledge-and-reasoning (subclass: math-reasoning) |
| Exec tier | `none` — no Docker, no sandbox, no tools |
| vLLM recipe | https://recipes.vllm.ai/Qwen/Qwen3-30B-A3B |

`fewshot=10` (the package default): the 10 few-shot examples (train split, seed-stable sample) go in a
system message, the package's CoT prompt asks for `ANSWER: $ANSWER` on the last line, and `match(numeric)`
scores the extracted number. Thinking on. Dataset pinned at revision `cc7b047b6e5`.

Qwen publishes no GSM8K figure for Qwen3-30B-A3B (the technical report's GSM8K numbers are 4-shot on the
*base* models), so this score is not comparable to any published Qwen number. It is the unpruned
reference for the [inference-optimization/Qwen3-30B-A3B-RAZOR20](../../inference-optimization_Qwen3-30B-A3B-RAZOR20/knowledge-and-reasoning/gsm8k)
comparison: harness, sampling, limits and concurrency are identical to that model's dir, so the two
scores are directly comparable.

## Files

- `serve.sh` — deploys the model with a vLLM server. vLLM-serve arguments live here (parallelism,
  reasoning/tool parsers, thinking on by default), taken from the official recipe; the recipe's
  default configuration targets 4x Intel Arc Pro B70 (32 GB cards), so its small-card flags
  (`--enforce-eager`, `--no-enable-prefix-caching`, `--block-size 64`, `--max-model-len 9472`) are
  dropped and TP is set for the host's GPUs (see the comment there).
- `run_eval.sh` — runs the Inspect task against that server. Inspect-side params live here
  (task, epochs, sampling params, max tokens, concurrency, thinking on per request).
- `server_requirements.txt` / `client_requirements.txt` — `pip freeze` of the vLLM and Inspect
  venvs that produced the results below, with the host (GPUs, driver, CUDA, Python) in the header.
- `local_orchestrator.sh` — runs everything in your local dev environment: activates the
  venvs, sets GPUs, starts `serve.sh` in the background, runs `run_eval.sh`, tears down.
  **This is the only file you should modify** to match the environment you run in.
- `assets/generate_config.json` — turns thinking on per request (`extra_body.chat_template_kwargs`,
  the Qwen3 switch; Qwen3 has no reasoning-effort levels).

## Run

### Setup (once per host)

```bash
# server: vLLM nightly (see server_requirements.txt's header for the exact tree that
# produced the results)
python3.12 -m venv <vllm-venv> && source <vllm-venv>/bin/activate
uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly

# client: Inspect
python3.12 -m venv <inspect-venv> && source <inspect-venv>/bin/activate
pip install -r client_requirements.txt          # or: pip install "inspect-evals==0.20.0" openai
```

The checkpoint resolves from the HF cache (nothing gated). The dataset is fetched from the Hub on
first use (nothing gated; anonymous downloads are rate-limited, so pre-fetch or set `HF_TOKEN`).

### Run the eval

```bash
EPOCHS=1 ./local_orchestrator.sh --limit 5      # smoke test; read the samples first
./local_orchestrator.sh                          # full run
inspect view --log-dir ./logs
```

## Results

With model generation config:

`temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768, max_connections=128, client_timeout=7200, epochs=1,
extra_body={'chat_template_kwargs': {'enable_thinking': True}}`

the following scores and token stats are obtained:

| metric | value |
|---|---|
| accuracy | 0.962 (1,269 of 1,319) |
| stderr | 0.005 |
| samples | 1,319 (1 epoch) |
| truncated (stop_reason=max_tokens) | 0 |
| unparsed answers | 0 |
| sample errors | 0 |

All 50 misses are wrong numeric answers with a well-formed `ANSWER:` line.
RAZOR20-pruned sibling (same protocol): 0.962 — identical.

| tokens / sample | input | output | reasoning |
|---|---|---|---|
| mean | 2,219 | 709 | 596 |
| median | 2,215 | 528 | 420 |
| max | 2,346 | 9,242 | 9,039 |

Input tokens are dominated by the shared 10-shot prompt. Total run time about 2 min on 2x B200
(128 concurrent samples), plus ~2-4 min server start.

## Patches for upstream

None.
